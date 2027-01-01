"""离线复核原版 V2 上限及基准记录。停机表仅在此使用，禁止导入在线策略。"""

import argparse
import csv
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

from scenarios.amec import AMECDataset
from visualization.limits import estimate_limits


def intact_finishes(row, size, ids, initial, outages):
    """完整加工片的乐观结束时刻。忽略其他片占用，适用每腔至多一次 V2 停机。"""
    finishes = []
    for k in ids:
        if not row[k]:
            continue
        t = initial
        a, b = outages.get(k, (0, 0))
        for _ in range(size):
            if t - 5 < b and t + row[k] > a:
                t = b + 5
            end = t + row[k]
            finishes.append(end)
            t = end + 60
            # 取片 5 秒后清洁 50 秒，清洁暂停的时间需要补足。
            if end + 5 < b and end + 55 > a:
                t += b - max(a, end + 5)
    return sorted(finishes)


def restart_capacity(case, device):
    """仅针对 V2 固定设备及单个 PM 至多停机一次的重做场景。"""
    if device["PM"]["processing_fault"] != "restart" or device["PM"]["cleaning_fault"] != "resume":
        raise ValueError("只适用于加工 restart、清洁 resume，不能用于加工续作")
    if device["TBS"]["slots_s"] != {"IN": 50, "OUT": 2}:
        raise ValueError("只适用于 V2 固定缓冲时间")
    outages = {int(pm[2:]) - 1: (start, end) for pm, start, end in case["faults"]}
    if len(outages) != len(case["faults"]):
        raise ValueError("不支持同一 PM 多次停机")
    counts = Counter(tuple(case["recipes"][name]) for name, _ in case["batch"].values())
    best = tuple(min(filter(None, col), default=0) for col in zip(*counts))
    lower = 0
    for row, size in [*counts.items(), (best, counts.total())]:
        first = min(filter(None, row[:4]))
        second = min(filter(None, row[4:]))
        # 各道最早开工、末次加工结束到回盒的最短余程，忽略机械臂争用。
        for ids, initial, tail in [(range(4), 45, 147 + second), (range(4, 9), 135 + first, 57)]:
            finishes = intact_finishes(row, size, ids, initial, outages)
            lower = max(lower, finishes[size - 1] + tail)
    return lower


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def audit(ds, split, reference=None):
    if split not in ("train", "validation"):
        raise ValueError("只核查训练和验证划分")
    ref = {}
    if reference:
        for row in read_csv(reference):
            if row["split"] == split:
                if row["case_id"] in ref:
                    raise ValueError("上限表编号重复")
                ref[row["case_id"]] = row
    result = {}
    for key in ds.ids(split, pm_faults=False):
        base = ds.detail(key)["scenario"]
        fault = ds.detail(key + "_pm")["scenario"]
        if any(list(base[k].items()) != list(fault[k].items()) for k in ("batch", "recipes")):
            raise ValueError(f"{key} 配对不一致")
        device = ds.device(key)
        limits = estimate_limits(base["recipes"], base["batch"], device)
        if not limits["available"]:
            raise ValueError(limits["reason"])
        n = len(base["batch"])
        capacity = restart_capacity(fault, device)
        lower = max(limits["lower_s"], capacity)
        record = dict(
            total_wafers=n,
            normal_arm_s=limits["arm_s"],
            normal_pm_s=limits["pm_s"],
            normal_lower_s=limits["lower_s"],
            normal_upper_wph=limits["batch_wph"],
            fault_capacity_s=capacity,
            fault_lower_s=lower,
            fault_upper_wph=3600 * n / lower,
        )
        if reference:
            prior = ref.pop(key)
            for name, value in record.items():
                if not isclose(value, float(prior[name]), rel_tol=1e-9):
                    raise ValueError(f"{key} {name} 与上限表不一致")
        result[key] = record
    if ref:
        raise ValueError("上限表有额外场景")
    return result


def check_cases(rows, limits):
    seen = set()
    safe = Counter()
    for row in rows:
        key, mode = row["case"], row["mode"]
        label = (key, mode, row["rule"])
        if label in seen or mode not in ("normal", "fault"):
            raise ValueError(f"重复或未知记录 {label}")
        seen.add(label)
        n = limits[key]["total_wafers"]
        elapsed = float(row["elapsed_s"])
        done = int(row["completed"])
        actual = float(row["wph"])
        if (
            int(row["total"]) != n
            or not 0 <= done <= n
            or elapsed < 0
            or (not elapsed and done)
            or not isclose(actual, 3600 * done / elapsed if elapsed else 0, rel_tol=1e-8)
        ):
            raise ValueError(f"晶圆数量或 WPH 错误 {label}")
        if row["success"] == "1":
            if (
                row["all_successful"] != "True"
                or done != n
                or int(row["damaged_count"])
                or int(row["residence_violation_count"])
                or not isclose(elapsed, float(row["makespan_s"]))
            ):
                raise ValueError(f"成功标记异常 {label}")
            if actual > limits[key][mode + "_upper_wph"] + 1e-8:
                raise ValueError(f"超过参考上限 {label}")
            safe[mode] += 1
    if not seen:
        raise ValueError("基准表为空")
    return len(seen), dict(safe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="原版 task1_v2 JSON 包")
    p.add_argument("--reference", type=Path, help="原版 paired_limits.csv")
    p.add_argument("--cases", type=Path, help="同版验证集的基准 cases.csv")
    args = p.parse_args()
    ds = AMECDataset(args.dataset)
    for split in ("train", "validation"):
        limits = audit(ds, split, args.reference)
        for mode in ("normal", "fault"):
            avg = mean(r[mode + "_upper_wph"] for r in limits.values())
            pooled = (
                3600
                * sum(r["total_wafers"] for r in limits.values())
                / sum(r[mode + "_lower_s"] for r in limits.values())
            )
            print(split, mode, len(limits), f"mean={avg:.4f} pooled={pooled:.4f}")
        if split == "validation" and args.cases:
            print("runs, safe", check_cases(read_csv(args.cases), limits))


if __name__ == "__main__":
    main()
