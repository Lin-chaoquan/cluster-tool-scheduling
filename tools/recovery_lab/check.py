"""Small train-only regression checks. Does not require any learned weights."""

from train import (
    AMECDataset,
    DEFAULT,
    Focus,
    ROOT,
    advance,
    choose,
    episode,
    phase,
    prepare,
    require,
    select_actions,
    torch,
)
from scenarios.generate_recovery import _audit
from compare import summarize
from AMEC.training.ppo import Record, gae
from types import SimpleNamespace


def check():
    ds = AMECDataset(DEFAULT)
    key = "train_0000_control_pm"
    require(ds.device(key)["PM"]["processing_fault"] == "resume", "expected native resume")
    try:
        Focus(ds, 42, [ROOT])
    except ValueError as e:
        require("restart" in str(e), "must reject incompatible starts")
    else:
        raise AssertionError("unsafe snapshot accepted")
    ep = prepare(episode(ds.path(key), 42))
    seen = set()
    while ep.state == "running":
        seen.add(phase(ep.o))
        advance(ep, select_actions(ep.a, ep.o, ep.info, choose))
    logs = ep.a.env.get_logs()
    chains, _ = _audit(logs, [])
    require(ep.state == "done" and {"interrupt", "returned", "reload"} <= seen, "partial recovery")
    require(len(chains) == 2 and all("restart_s" in e for e in chains), "missing restart")
    for e in chains:
        durations = [
            v["duration_s"]
            for v in logs
            if v["event"] == "processing_started"
            and v["wafer_id"] == e["wafer"]
            and v["time"] == e["restart_s"]
        ]
        left = [
            v["remaining_s"]
            for v in logs
            if v["event"] == "return_required"
            and v["wafer_id"] == e["wafer"]
            and v["time"] == e["interrupt_s"]
        ]
        require(len(left) == 1 and left == durations, "lost processing progress")
        print(e["wafer"], "resume", left[0], "s")
    choice = SimpleNamespace(value=torch.tensor(0.0))
    adv, _ = gae([Record(None, choice, 1, 1, False, True, 2), Record(None, choice, 100, 1, True, False)])
    require(adv.tolist() == [3, 100], "GAE crossed a window")

    def fake(arm, k, speed):
        return dict(
            arm=arm,
            key=k,
            total=20,
            safe=int(speed > 0),
            wph_zero=speed,
            hits=0,
            returned=0,
            reopened=0,
            damaged=0,
            violations=0,
        )

    test = summarize(
        [fake("before", "x", 20), fake("after", "x", 22), fake("before", "y", 20), fake("after", "y", 0)], []
    )
    require(
        test["common_wph_delta"] == 2 and test["zero_wph_delta"] == -9 and test["lost_safe"] == 1,
        "unsafe paired metrics",
    )
    print("PASS resume, snapshot isolation, GAE cutoff and paired scoring")


if __name__ == "__main__":
    check()
