"""Paired full episodes + short on-policy recovery segments. Only train IDs."""

from pathlib import Path
import argparse
import hashlib
import json
import random
from collections import defaultdict

from lab_paths import ROOT, use_amec

use_amec()
import torch
from AMEC.common.recovery import episode, Tempered, PROFILES
from AMEC.training.actor import advance
from AMEC.training.ppo_rollout import Rollouts
from AMEC.training.train_PPO import optimizer_for
from AMEC.training.ppo import update
from AMEC.model.recovery import prepare, Recovered, Repair
from AMEC.model.residual import Residual
from AMEC.model.port_policy import PortPolicy
from AMEC.evaluation.evaluate_PPO import restore, SCHEMA
from scenarios.amec import AMECDataset
from scenarios.amec_episode import training_episode
from scenarios.start_index import start_index
from rl_adapter.training import TrainingEnv
from visualization.policy import choose
from run_simulation import select_actions

DEFAULT = ROOT / "exp/datasets/task1_v2_resume"


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def phase(o):
    # The order only names the current state for sampling. Never feed it to the actor.
    if any(w["return_required"] for w in o["W_extra"]):
        return "interrupt"
    if o["reentry"]:
        return "returned"
    if any(w["is_reentry"] for w in o["W_extra"]):
        return "reload"
    return None


def active_decision(r):
    x = r.obs
    return len(x.reentry) > 0 or bool(x.wafer_extra[:, 2:4].any().item())


def eligible(ep, target):
    if target != "choice":
        return phase(ep.o) == target
    if not ep.o["reentry"] or ep.info["progress"]["status"] in ("blocked", "finished"):
        return False
    rows = ep.info["candidates"]["EFEM"]
    if not rows:
        return False
    mask = ep.a.get_conditional_mask("EFEM", {})
    legal = [row["action_type"] for row, allowed in zip(rows, mask) if allowed]
    return "RELOAD" in legal and len(legal) > 1


class Focus:
    def __init__(self, ds, seed, starts, reload_choice=False):
        self.targets = ("interrupt", "choice" if reload_choice else "interrupt", "returned", "reload")
        require(not (starts and reload_choice), "--reload-choice requires live DES starts")
        self.ds, self.rng, self.count = ds, random.Random(seed), 0
        self.seed = seed
        self.keys = list(ds.ids("train", pm_faults=True))
        require(self.keys, "missing train fault pairs")
        self.mode = ds.device(self.keys[0])["PM"]["processing_fault"]
        self.banks = defaultdict(list)
        if starts:
            require(self.mode == "restart", "旧恢复快照只适用于 restart。续作请省略 --starts")
            seen = set()
            for root in starts:
                for sid, row in start_index(root).items():
                    if "phase" not in row or not any(
                        p in row["phase"].split("+") for p in ("interrupt", "returned", "reload")
                    ):
                        continue
                    key = row["case_id"] + "_pm"
                    if key not in self.keys:
                        continue
                    identity = (row["source_id"], row["snapshot_sha256"])
                    if identity in seen:
                        continue
                    require(
                        ds.metadata(key)["sha256"] == row["scenario_sha256"]
                        and digest(ds.config(key)) == row["config_sha256"],
                        "snapshot mismatch " + sid,
                    )
                    self.banks[row["source_id"]].append((root, sid, key))
                    seen.add(identity)
            require(self.banks, "没有匹配的训练起点")
            print("bank", len(self.banks), "sources", len(seen), "eligible unique starts")
        self.queue = []

    def sample(self):
        # First draw a source, then select one of its available points.
        for _ in range(32):
            seed = self.seed + self.count
            self.count += 1
            if self.banks:
                root, sid, key = self.rng.choice(self.banks[self.rng.choice(sorted(self.banks))])
                t = TrainingEnv(starts=root)
                ep = training_episode(t, *t.reset(mode="random", start_id=sid), seed=seed)
            else:
                if not self.queue:
                    self.queue = self.keys.copy()
                    self.rng.shuffle(self.queue)
                key = self.queue.pop()
                sid = ""
                ep = prepare(episode(self.ds.path(key), seed))
                target = self.rng.choice(self.targets)
                # No lookahead or actions from the reference in PPO records.
                while ep.state == "running" and not eligible(ep, target):
                    if ep.info["progress"]["status"] == "blocked":
                        break
                    advance(ep, select_actions(ep.a, ep.o, ep.info, choose))
                if not eligible(ep, target):
                    continue
            if (
                ep.state != "running"
                or ep.info["progress"]["status"] in ("blocked", "finished")
                or not phase(ep.o)
            ):
                continue
            require(ep.info["rules"]["PM"]["processing_fault"] == self.mode, "wrong PM mode")
            return ep, dict(
                key=key,
                sid=sid,
                start=ep.info["time"],
                phase=phase(ep.o),
                target="bank" if self.banks else target,
            )
        raise RuntimeError("连续 32 次未找到可接管现场，请检查故障输入及 DES 版本")

    def batch(self, policy, n, window):
        records, segments = [], []
        while len(records) < n:
            ep, segment = self.sample()
            env = ep.a.env
            prior = env.get_metrics()
            part, m = ep.collect(policy, min(n - len(records), window), "sample")
            require(part and active_decision(part[0]), "unobservable recovery start")
            curr = env.get_metrics()
            segment.update(
                steps=len(part),
                status=ep.state,
                interrupted=curr["processing_interruptions"] - prior["processing_interruptions"],
                returned=curr["fault_returns"] - prior["fault_returns"],
                damaged=m["delta_damaged_count"],
                violations=m["delta_residence_violation_count"],
            )
            segments.append(segment)
            records.extend(part)
        return records, segments


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    ds = AMECDataset(a.data)
    ids = list(ds.ids("train", pm_faults=False))
    require(ids and all(k.startswith("train_") for k in ids), "empty or unsafe split")
    normal = Rollouts([ds.path(k) for k in ids], a.seed)
    fault = Rollouts([ds.path(k + "_pm") for k in ids], a.seed + 10000)
    bank = Focus(ds, a.seed + 20000, a.starts, a.reload_choice)
    if a.smoke:
        net = Recovered(Residual(PortPolicy()), Repair(True)).to(a.device)
    else:
        net, _ = restore(a.checkpoint, a.device)
    opt = optimizer_for(net, a.actor_lr, a.critic_lr)
    policy = Tempered(net, PROFILES[a.profile]).eval()
    per = a.steps // 4
    counts = {"normal": per, "fault": (3 - a.focus) * per, "focus": a.focus * per}
    plan = dict(
        mode=bank.mode,
        train_pairs=len(ids),
        counts=counts,
        train_manifest=digest(a.data / "train_manifest.json"),
        init="random_smoke" if a.smoke else digest(a.checkpoint),
        options={k: str(v) for k, v in vars(a).items() if k not in ("checkpoint", "starts", "out", "data")},
    )
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    print(plan, flush=True)
    for it in range(1, a.iterations + 1):
        torch.manual_seed(a.seed + it - 1)
        total = []
        segments = {}
        active = {}
        active_choices = {}
        for kind, stream in [("normal", normal), ("fault", fault), ("focus", bank)]:
            n = counts[kind]
            if not n:
                continue
            part, segments[kind] = (
                stream.batch(policy, n, a.window) if kind == "focus" else stream.batch(policy, n)
            )
            require(len(part) == n and (part[-1].terminal or part[-1].cutoff), "segment not closed")
            active[kind] = sum(active_decision(r) for r in part)
            active_choices[kind] = sum(
                active_decision(r) and bool((r.choice.masks.sum(1) > 1).any()) for r in part
            )
            total.extend(part)
        # Each independent segment has a terminal or a bootstrap cutoff; GAE cannot cross it.
        require(len(total) == a.steps, "wrong decision budget")
        trace = []
        before = [p.detach().clone() for p in net.parameters() if p.requires_grad]
        stats = update(
            policy,
            opt,
            total,
            epochs=a.epochs,
            batch=a.minibatch,
            clip_ratio=0.2,
            gae_lambda=0.95,
            entropy_coef=0.01,
            target_kl=0.02,
            trace=trace,
        )
        changed = any(
            not torch.equal(x, y) for x, y in zip(before, [p for p in net.parameters() if p.requires_grad])
        )
        require(trace and changed, "PPO 没有有效参数更新，请增加步数")
        row = dict(
            iteration=it,
            steps=len(total),
            active=active,
            active_total=sum(active.values()),
            changed=changed,
            active_choices=active_choices,
            segments=segments,
            **stats,
        )
        with (a.out / "training.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            it,
            "active",
            active,
            "updates",
            stats["optimizer_steps"],
            "loss",
            round(stats["loss"], 5),
            flush=True,
        )
        if not a.smoke and (it == a.iterations or it % a.every == 0):
            torch.save(
                dict(schema=SCHEMA, model=net.state_dict(), slack=net.repair.slack, iteration=it),
                a.out / f"iter_{it:04d}.pt",
            )


def args():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true", help="random net, no weights saved")
    g.add_argument("--checkpoint", type=Path, help="full AMEC amec-ppo-v1 model")
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--reload-choice", action="store_true", help="also sample when EFEM can choose RELOAD")
    p.add_argument("--starts", type=Path, nargs="+", help="optional restart-only snapshot roots")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--profile", choices=tuple(PROFILES), default="uniform25")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True, help="fresh output directory")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--focus", type=int, choices=[0, 1, 2], default=2, help="recovery quarters of each update")
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=32)
    p.add_argument("--actor-lr", type=float, default=1e-5)
    p.add_argument("--critic-lr", type=float, default=3e-5)
    a = p.parse_args()
    if a.steps % 4 or min(a.steps, a.window, a.iterations, a.epochs, a.every, a.minibatch) <= 0:
        p.error("positive counts required; steps must be divisible by 4")
    return a


if __name__ == "__main__":
    run(args())
