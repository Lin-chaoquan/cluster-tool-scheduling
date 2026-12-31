"""离线复跑续作损片批次，核查同臂完工冲突。只诊断，不修改发令或故障计划。"""

import argparse
import csv
from pathlib import Path

from evaluation.audit_v2_wph import read_csv
from rl_adapter import RLAdapter
from run_simulation import run_episode
from scenarios.amec import AMECDataset
from simulator.topology import ToolTopology
from visualization.policy import choose


def damage_details(logs):
    """标准 TM 下相邻两次完成取片至少相隔 30 秒，两片完工相差 <5 秒则必有一片超时。"""
    completed = {}
    picks = {}
    damaged = []
    for e in logs:
        if e["event"] == "processing_completed":
            completed[e["wafer_id"], e["device_id"]] = e["time"]
        elif e["event"] == "pick_completed" and e["port_id"] in ToolTopology.pm_stage:
            picks[e["wafer_id"], e["port_id"]] = e["time"]
        elif e["event"] == "damaged":
            damaged.append(e)
    for e in damaged:
        wafer, pm = e["wafer_id"], e["device_id"]
        end = completed[wafer, pm]
        peers = [
            (abs(t - end), w, other)
            for (w, other), t in completed.items()
            if w != wafer and ToolTopology.pm_stage[other] == ToolTopology.pm_stage[pm]
        ]
        gap, peer, port = min(peers, default=(None, None, None))
        yield dict(
            wafer=wafer,
            pm=pm,
            end_s=end,
            deadline_s=e["residence_deadline_s"],
            picked_s=picks.get((wafer, pm)),
            peer=peer,
            peer_pm=port,
            gap_s=gap,
            conflict=int(gap is not None and gap < 5),
        )


def diagnose(ds, row):
    key = row["case"] + "_pm"
    if (
        not key.startswith("validation_")
        or row["processing_fault"] != "resume"
        or row["rule"] != "REF"
        or row["mode"] != "fault"
    ):
        raise ValueError("仅支持 REF 续作故障验证记录")
    env = ds.make_env(key)
    if env.get_rules()["PM"]["processing_fault"] != "resume":
        raise ValueError("需要续作包")
    result = run_episode(RLAdapter(env), choose, seed=0, max_steps=3000)
    m = result["metrics"]
    items = list(damage_details(env.get_logs()))
    if (
        result["status"] != row["status"]
        or m["elapsed_s"] != float(row["elapsed_s"])
        or len(items) != m["damaged_count"]
        or len(items) != int(row["damaged_count"])
    ):
        raise ValueError(f"{key} 损片回放不一致")
    return [dict(case=row["case"], **entry) for entry in items]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--replay", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    ds = AMECDataset(args.dataset)
    entries = [
        entry
        for row in read_csv(args.replay)
        if row["processing_fault"] == "resume" and int(row["damaged_count"])
        for entry in diagnose(ds, row)
    ]
    if entries:
        with args.out.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    print("损片", len(entries), "其中存在同臂完工间隔不足 5 秒", sum(e["conflict"] for e in entries))


if __name__ == "__main__":
    main()
