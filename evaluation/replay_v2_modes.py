"""用同一参考规则重跑验证集的重做与续作故障版本。"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from scenarios.amec import AMECDataset
from visualization.policy import choose


@lru_cache(maxsize=2)
def _dataset(root):
    return AMECDataset(root)


def replay(job):
    restart, resume, key = job
    if not key.startswith("validation_") or not key.endswith("_pm"):
        raise ValueError("只允许验证集故障场景")
    first, second = (_dataset(root).detail(key) for root in (restart, resume))
    if first["config"]["PM"]["processing_fault"] != "restart":
        raise ValueError("重做配置错误")
    expected = dict(
        first, config=dict(first["config"], PM=dict(first["config"]["PM"], processing_fault="resume"))
    )
    if expected != second or any(
        list(first["scenario"][field]) != list(second["scenario"][field])
        for field in ("batch", "recipes")
    ):
        raise ValueError(f"{key} 双版本输入不一致")
    pair = []
    for item in (first, second):
        device = item["config"]
        env = make_env(item["scenario"], config=device, check_invariants=True)
        result = run_episode(RLAdapter(env), choose, seed=0, max_steps=3000)
        m = result["metrics"]
        safe = (
            result["status"] == "finished"
            and m["all_successful"]
            and m["completed"] == m["total"]
            and not m["damaged_count"]
            and not m["residence_violation_count"]
        )
        pair.append(
            dict(
                case=key.removesuffix("_pm"),
                mode="fault",
                rule="REF",
                processing_fault=device["PM"]["processing_fault"],
                status=result["status"],
                success=int(safe),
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
            )
        )
    return pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--restart", type=Path, required=True)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    keys, other = (
        _dataset(root).ids("validation", pm_faults=True) for root in (args.restart, args.resume)
    )
    if not keys or set(keys) != set(other):
        raise ValueError("两份验证集的故障场景编号不一致或为空")
    jobs = ((args.restart, args.resume, k) for k in keys)
    with (
        ProcessPoolExecutor(args.workers) as pool,
        args.out.open("x", encoding="utf-8-sig", newline="") as f,
    ):
        for i, rows in enumerate(pool.map(replay, jobs), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            if i % 32 == 0 or i == len(keys):
                f.flush()
                print(i, "/", len(keys), flush=True)


if __name__ == "__main__":
    main()
