"""复核 V2 续作上界和两种机制的配对回放。仅使用 train 与 validation。"""

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import mean

from evaluation.audit_v2_wph import check_cases, read_csv
from evaluation.resume_limits import resume_limits
from scenarios.amec import AMECDataset


def audit_resume(ds, split):
    if split not in ("train", "validation"):
        raise ValueError("只复核训练集与验证集")
    results = {}
    for key in ds.ids(split, pm_faults=False):
        normal, fault = ds.detail(key), ds.detail(key + "_pm")
        case = fault["scenario"]
        if normal["config"] != fault["config"] or any(
            list(normal["scenario"][k].items()) != list(case[k].items()) for k in ("batch", "recipes")
        ):
            raise ValueError(f"{key} 普通与故障版本不匹配")
        results[key] = dict(fault_count=len(case["faults"]), **resume_limits(case, fault["config"]))
    if not results:
        raise ValueError("空数据集")
    return results


def paired_rows(rows, limits):
    """严格检查本工具的 REF 回放。漏批、错版或 WPH 超界均报错。"""
    indexed = {"restart": {}, "resume": {}}
    for row in rows:
        mode = row["processing_fault"]
        key = row["case"]
        if (
            mode not in indexed
            or key not in limits
            or key in indexed[mode]
            or row["rule"] != "REF"
            or row["mode"] != "fault"
        ):
            raise ValueError(f"{key} 未知或重复的回放记录")
        if (
            row["status"] not in ("finished", "blocked", "step_limit")
            or row["all_successful"] not in ("True", "False")
            or any(not isfinite(float(row[k])) for k in ("wph", "elapsed_s"))
            or min(int(row["damaged_count"]), int(row["residence_violation_count"])) < 0
        ):
            raise ValueError(f"{key} 状态、时间或计数异常")
        hits = int(row["processing_interruptions"])
        returns = int(row["fault_returns"])
        if not 0 <= returns <= hits <= limits[key]["fault_count"]:
            raise ValueError(f"{key} 中断或回盒次数异常")
        safe = (
            row["status"] == "finished"
            and row["all_successful"] == "True"
            and int(row["completed"]) == int(row["total"])
            and not int(row["damaged_count"])
            and not int(row["residence_violation_count"])
        )
        if row["success"] != str(int(safe)) or (safe and hits != returns):
            raise ValueError(f"{key} 安全标记或回盒计数错误")
        if safe and mode == "resume":
            branch = limits[key]["hit_lower_s" if hits else "no_hit_lower_s"]
            if branch is None or float(row["elapsed_s"]) + 1e-8 < branch:
                raise ValueError(f"{key} 续作工期短于实测中断类型对应下界")
        indexed[mode][key] = row
    for mode, data in indexed.items():
        if data.keys() != limits.keys():
            raise ValueError(f"{mode} 回放未覆盖全部验证批次")
        # 不打断加工时的分支沿用历史 restart 上界。续作必须使用独立分支。
        table = limits
        if mode == "restart":
            table = {
                k: dict(v, fault_upper_wph=3600 * v["total_wafers"] / v["no_hit_lower_s"])
                for k, v in limits.items()
            }
        check_cases(data.values(), table)
    return [(indexed["restart"][k], indexed["resume"][k]) for k in limits]


def summarize(pairs):
    common = [(float(a["wph"]), float(b["wph"])) for a, b in pairs if a["success"] == b["success"] == "1"]
    return dict(
        pairs=len(pairs),
        restart_safe=sum(int(a["success"]) for a, _ in pairs),
        resume_safe=sum(int(b["success"]) for _, b in pairs),
        restart_damaged=sum(int(a["damaged_count"]) for a, _ in pairs),
        resume_damaged=sum(int(b["damaged_count"]) for _, b in pairs),
        common=len(common),
        restart_wph=mean(a for a, _ in common) if common else None,
        resume_wph=mean(b for _, b in common) if common else None,
        faster=sum(b > a for a, b in common),
        equal=sum(b == a for a, b in common),
        slower=sum(b < a for a, b in common),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="task1_v2_resume 目录")
    p.add_argument("--replay", type=Path, help="replay_v2_modes 输出的完整 CSV")
    p.add_argument("--out", type=Path, help="保存逐批上限到新的 CSV 文件")
    args = p.parse_args()
    ds = AMECDataset(args.dataset)
    all_rows = []
    for split in ("train", "validation"):
        limits = audit_resume(ds, split)
        all_rows.extend(dict(split=split, case=k, **v) for k, v in limits.items())
        data = limits.values()
        pooled = 3600 * sum(v["total_wafers"] for v in data) / sum(v["fault_lower_s"] for v in data)
        print(
            split,
            len(limits),
            f"mean={mean(v['fault_upper_wph'] for v in data):.4f}",
            f"pooled={pooled:.4f}",
            "低于普通工期下界的批数",
            sum(v["fault_lower_s"] < v["normal_lower_s"] for v in data),
        )
        if split == "validation" and args.replay:
            pairs = paired_rows(read_csv(args.replay), limits)
            print("validation", summarize(pairs))
            for tag in ("control", "length", "timing", "bottleneck"):
                print(tag, summarize([(a, b) for a, b in pairs if a["case"].endswith("_" + tag)]))
    if args.out:
        with args.out.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == "__main__":
    main()
