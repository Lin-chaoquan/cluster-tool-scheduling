"""Use AMEC's real Episode and TrainingEnv with a visible-state teacher. Train only."""

import json

from lab_paths import ROOT, use_amec

use_amec()
from AMEC.common.recovery import episode
from AMEC.training.actor import advance
from AMEC.environment.state import frame
from scenarios.amec import AMECDataset
from scenarios.amec_episode import training_episode
from rl_adapter.training import TrainingEnv
from run_simulation import select_actions
from visualization.policy import choose

DATA = ROOT / "exp/datasets/task1_v2_resume"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def step(ep):
    sel = select_actions(ep.a, ep.o, ep.info, choose)
    advance(ep, sel)


def check(path, expected):
    ep = episode(path, 42)
    env = ep.a.env
    require(ep.info["rules"]["PM"]["processing_fault"] == expected, "wrong mode")
    encoded = False
    while ep.state == "running":
        if ep.o["reentry"]:
            x = frame(ep.o, ep.info, ep.guard.steps, ep.pending)
            for i, r in enumerate(ep.o["reentry"]):
                require(bool(x.reentry[i, -1]) == (expected == "resume"), "wrong feature")
                require(abs(float(x.reentry[i, -2]) - r["remaining_processing"]) < 1e-5, "remaining feature")
                encoded = True
        step(ep)
    require(ep.state == "done" and encoded, "missing reentry frame")
    logs = env.get_logs()
    results = []
    case = json.loads(path.read_bytes())
    for ix, hit in enumerate(logs):
        if hit["event"] != "return_required":
            continue
        w = hit["wafer_id"]
        future = [e for e in logs[ix + 1 :] if e.get("wafer_id") == w]
        ret = next(e for e in future if e["event"] == "fault_returned")
        reload = next(e for e in future if e["event"].startswith("RELOAD"))
        after = next(e for e in future if e["event"] == "processing_started")
        prior = next(
            e for e in reversed(logs[:ix]) if e.get("wafer_id") == w and e["event"] == "processing_started"
        )
        left = prior["time"] + prior["duration_s"] - hit["time"]
        pm = int(after["device_id"][2:])
        full = case["recipes"][case["batch"][w][0]][pm - 1]
        require(full > 0 and (1 if pm <= 4 else 2) == hit["stage"], "wrong PM")
        require(hit["time"] <= ret["time"] <= reload["time"] < after["time"], "order")
        require(left == hit["remaining_s"] > 0, "processing progress")
        require(after["duration_s"] == (left if expected == "resume" else full), "wrong duration")
        results.append((w, left, after["duration_s"]))
    require(len(results) == env.get_metrics()["processing_interruptions"] > 0, "missed hit")
    print(path.stem, expected, results, "damaged", env.get_metrics()["damaged_count"])
    return results


def main():
    ds = AMECDataset(DATA)
    k = "train_0000_control_pm"
    t = TrainingEnv(dataset=ds)
    pair = t.reset(mode="empty", scenario=k, seed=42)
    require(pair == t.reset(mode="empty", scenario=k[:-3], seed=42), "initial difference")
    x = t.reset(mode="expert", scenario=k, policy=choose, start_time=789, seed=42)
    ep = training_episode(t, *x)
    require(
        ep.a is t.adapter and ep.info["time"] == 789 and ep.initial_metrics["processing_interruptions"] == 2,
        "lost state",
    )
    while ep.state == "running" and ep.info["time"] < 1150:
        step(ep)
    restarts = [
        e["duration_s"]
        for e in ep.a.env.get_logs()
        if e["event"] == "processing_started" and e["wafer_id"] in ("W04", "W05") and e["time"] > 789
    ]
    require(restarts == [94, 160], "handover failed")
    print("PASS TrainingEnv takeover at 789 s", restarts)
    for key in [k, "train_0007_control_pm", "train_0008_vary_pm", "train_0011_vary_pm"]:
        require(ds.device(key)["PM"]["processing_fault"] == "resume", "catalog mode")
        check(ds.path(key), "resume")
    print("PASS recovery semantics, including repeated interruption")
    import torch
    from AMEC.model.port_policy import PortPolicy
    from AMEC.model.recovery import Recovered, Repair
    from AMEC.model.residual import Residual
    from AMEC.training.ppo import update

    torch.set_num_threads(1)
    torch.manual_seed(42)
    net = Recovered(Residual(PortPolicy()), Repair(True)).eval()
    before = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    sample = t.reset(mode="expert", scenario=k, policy=choose, start_time=789, seed=42)
    ep = training_episode(t, *sample)
    records, metrics = ep.collect(net, 16)
    require(records[0].obs.reentry[:, -1].any().item(), "missing recovery feature in PPO")
    stats = update(net, opt, records, epochs=1, batch=16)
    require(
        stats["optimizer_steps"] and any(not torch.equal(x, p) for x, p in zip(before, net.parameters())),
        "no update",
    )
    require(all(torch.isfinite(p).all().item() for p in net.parameters()), "nonfinite parameters")
    print("PASS post-fault PPO", len(records), "steps", stats["optimizer_steps"], "update")


if __name__ == "__main__":
    main()
