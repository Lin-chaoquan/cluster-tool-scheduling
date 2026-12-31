"""在同一 V2 续作故障集对比 REF 和取片保护。按批记录结果与实际决策变化。"""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean

from evaluation.diagnose_resume import damage_details
from rl_adapter import RLAdapter
from run_simulation import run_episode
from scenarios.amec import AMECDataset
from tools.recovery_lab.pickup_guard import protect
from visualization.policy import choose as reference


@lru_cache(maxsize=1)
def _dataset(root):
    return AMECDataset(root)


def keys_for(ds, split):
    if split not in ("train", "validation"):
        raise ValueError("只支持训练和验证")
    keys = ds.ids(split, pm_faults=False)
    if split == "train":
        keys = Random(2026).sample(keys, min(32, len(keys)))
    return [k + "_pm" for k in keys]


def run(job):
    root, key, rule = job
    if (
        not key.startswith(("train_", "validation_"))
        or not key.endswith("_pm")
        or rule not in ("REF", "GUARD")
    ):
        raise ValueError("只支持训练和验证的故障场景，以及 REF、GUARD 两种规则")
    env = _dataset(root).make_env(key)
    if env.get_rules()["PM"]["processing_fault"] != "resume":
        raise ValueError("仅支持 task1_v2_resume")
    changes = []

    def controlled(obs, actor, rows, mask, prefix):
        initial = reference(obs, actor, rows, mask, prefix)
        index, reason = protect(obs, actor, rows, mask, initial)
        if reason:
            changes.append(
                dict(
                    case=key[:-3],
                    time_s=obs["time_s"],
                    actor=actor,
                    reason=reason,
                    original=rows[initial]["command"],
                    selected=rows[index]["command"],
                )
            )
        return index

    policy = controlled if rule == "GUARD" else reference
    result = run_episode(RLAdapter(env), policy, seed=0, max_steps=3000)
    m = result["metrics"]
    good = (
        result["status"] == "finished"
        and m["all_successful"]
        and m["completed"] == m["total"]
        and not m["damaged_count"]
        and not m["residence_violation_count"]
    )
    counts = Counter(item["reason"] for item in changes)
    damage = [dict(case=key[:-3], rule=rule, **item) for item in damage_details(env.get_logs())]
    if len(damage) != m["damaged_count"]:
        raise ValueError(f"{key} 损片数与日志不一致")
    row = dict(
        case=key[:-3],
        mode="fault",
        rule=rule,
        processing_fault="resume",
        status=result["status"],
        success=int(good),
        **{
            k: m[k]
            for k in (
                "total",
                "completed",
                "elapsed_s",
                "makespan_s",
                "wph",
                "all_successful",
                "damaged_count",
                "residence_violation_count",
                "processing_interruptions",
                "fault_returns",
            )
        },
        **{k: counts[k] for k in ("defer", "reroute", "priority")},
        conflicts=sum(d["conflict"] for d in damage),
    )
    return row, changes, damage


def summary(rows):
    """只在两个规则都安全完成的相同批次比较吞吐率。"""
    indexed = {"REF": {}, "GUARD": {}}
    for r in rows:
        k, rule = r["case"], r["rule"]
        if (
            rule not in indexed
            or k in indexed[rule]
            or r["processing_fault"] != "resume"
            or r["mode"] != "fault"
            or str(r["success"]) not in ("0", "1")
        ):
            raise ValueError(f"{k} 重复记录或工况错误")
        indexed[rule][k] = r
    old, new = indexed.values()
    if (
        not old
        or old.keys() != new.keys()
        or any(int(old[k]["total"]) != int(new[k]["total"]) for k in old)
    ):
        raise ValueError("缺少配对或片数不同")
    common = [k for k in old if int(old[k]["success"]) and int(new[k]["success"])]
    result = {"pairs": len(old), "common": len(common)}
    for rule, records in indexed.items():
        result[rule] = dict(
            safe=sum(int(r["success"]) for r in records.values()),
            damaged=sum(int(r["damaged_count"]) for r in records.values()),
            mean_wph=mean(float(records[k]["wph"]) for k in common) if common else None,
        )
    return result


def write_rows(path, items):
    if items:
        with path.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--split", choices=("train", "validation"), default="train")
    p.add_argument("--rule", choices=("both", "REF", "GUARD"), default="both")
    args = p.parse_args()
    keys = keys_for(_dataset(args.dataset), args.split)
    rules = ("REF", "GUARD") if args.rule == "both" else (args.rule,)
    jobs = [(args.dataset, k, r) for k in keys for r in rules]
    args.out.mkdir(parents=True, exist_ok=False)
    records, changes, damage = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for row, decisions, issues in pool.map(run, jobs):
            records.append(row)
            changes.extend(decisions)
            damage.extend(issues)
            if len(records) % 32 == 0 or len(records) == len(jobs):
                print(len(records), "/", len(jobs), flush=True)
    write_rows(args.out / "cases.csv", records)
    write_rows(args.out / "changes.csv", changes)
    write_rows(args.out / "damage.csv", damage)
    if len(rules) == 2:
        print(summary(records))


if __name__ == "__main__":
    main()
