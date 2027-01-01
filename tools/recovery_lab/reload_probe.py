"""Train-only controlled experiment. Prioritize legal RELOAD after EXIT, no lookahead."""

from coverage_probe import ROOT, dataset, random, RLAdapter, choose, select_actions, _audit
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from pathlib import Path
import argparse, csv, json


def run(args):
    root, k, priority = args
    env = dataset(root).make_env(k)
    a = RLAdapter(env)
    obs, info = a.reset(seed=42)
    if info["rules"]["PM"]["processing_fault"] != "resume":
        raise ValueError("Need V2 resume")
    overrides = 0

    def policy(obs, actor, rows, mask, prefix):
        nonlocal overrides
        old = choose(obs, actor, rows, mask, prefix)
        if priority and actor == "EFEM" and rows[old]["action_type"] not in ("EXIT", "RELOAD"):
            choices = [r for r, ok in zip(rows, mask) if ok and r["action_type"] == "RELOAD"]
            if choices:
                overrides += 1
                return next((r for r in choices if r["transfer_mode"] == "LAST"), choices[0])["candidate_id"]
        return old

    state = "limit"
    for _ in range(3400):
        if info["progress"]["status"] == "blocked":
            state = "blocked"
            break
        sel = select_actions(a, obs, info, policy)
        obs, _, done, blocked, info = a.step(sel)
        if done or blocked:
            state = "done" if done else "blocked"
            break
    m = env.get_metrics()
    good = (
        state == "done"
        and m["all_successful"]
        and m["completed"] == m["total"]
        and not (m["damaged_count"] or m["residence_violation_count"])
    )
    chains, _ = _audit(env.get_logs(), [])
    return dict(
        key=k,
        arm="priority" if priority else "reference",
        overrides=overrides,
        state=state,
        safe=int(good),
        hits=len(chains),
        reopened=sum("restart_s" in c for c in chains),
        damaged=m["damaged_count"],
        violations=m["residence_violation_count"],
        total=m["total"],
        completed=m["completed"],
        elapsed_s=m["elapsed_s"],
        zero_wph=3600 * m["total"] / m["elapsed_s"] if good else 0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "exp/datasets/task1_v2_resume")
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("priority.csv"))
    args = p.parse_args()
    keys = random.Random(2026).sample(dataset(args.dataset).ids("train", pm_faults=False), args.pairs)
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(run, [(args.dataset, k + "_pm", flag) for k in keys for flag in (False, True)]))
    with args.out.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    common = {a["key"] for a, b in zip(rows[::2], rows[1::2]) if a["safe"] and b["safe"]}
    for part in rows[::2], rows[1::2]:
        print(
            part[0]["arm"],
            json.dumps(
                dict(
                    changed_batches=sum(r["overrides"] > 0 for r in part),
                    blocked=sum(r["state"] != "done" for r in part),
                    common_safe=len(common),
                    common_wph=mean(r["zero_wph"] for r in part if r["key"] in common) if common else None,
                    zero_wph=mean(r["zero_wph"] for r in part),
                    **{
                        k: sum(r[k] for r in part)
                        for k in ["overrides", "hits", "safe", "reopened", "damaged", "violations"]
                    },
                )
            ),
        )
