"""给四个划分增加单/双 PM 故障，按实际开工定位，定时重跑核验。"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from random import Random

from scenarios.catalog import MAX_DURATION, earliest_pm_start
from scenarios.generate_pm_faults import CONFIG_SHA, POLICY, MissingProcessingEvent, reference

SEED = 20261229
SOURCE = Path("outputs/task1_extra_v2")
OUT = Path("outputs/task1_pm_v2")
INPUT_SHA = "3940e3140eb8922e3c6fca9f0a4cc938409daf5b753ee5425f750f6c2f811b18"


def _durations(rng, split, size):
    """按事件位置分层。首尾样本保留边界值，其他在各档内按整数秒抽取。"""
    bands = [(15, 60), (61, 180), (181, 300), (301, MAX_DURATION[split])]
    if split == "stress":
        bands = bands[:3] + [(301, 480), (481, 600), (481, 600)]
    values = []
    for i in range(size):
        lo, hi = bands[i % len(bands)]
        values.append(lo if i < len(bands) else hi if i < 2 * len(bands) else rng.randint(lo, hi))
    rng.shuffle(values)
    return values


def plans(rows):
    """同来源变体共享故障数量、时长、名义工序、加工进度和开工序号档。"""
    strata = defaultdict(set)
    for row in rows:
        split = row["split"]
        strata[split, row["tag"] if split == "train" else "paired"].add(row["source_id"])
    result = {}
    for (split, tag), group in sorted(strata.items()):
        rng = Random(f"{SEED}/{split}/{tag}")
        ids = sorted(group)
        rng.shuffle(ids)
        n = len(ids)
        dual = n * 3 // 4 if split == "stress" else n // 2
        for members, count in ((ids[:dual], 2), (ids[dual:], 1)):
            times = [_durations(rng, split, len(members)) for _ in range(count)]
            stages = [i % 2 + 1 for i in range(len(members))]
            rng.shuffle(stages)
            for i, key in enumerate(members):
                # 1/8 来源取中、后段，其他覆盖前四次开工。按批长折算。
                position = (1, 2, 3, 4, 1, 2, 3, -50, 1, 2, 3, 4, 1, 2, 3, -75)[i % 16]
                result[key] = (stages[i], position, rng.choice((1, 1, 2, 3)),
                               tuple((rng.randint(10, 90), band[i]) for band in times))
    return result


def _select(case, config, spec, rank, *, stage=None):
    """已注入的故障保留在本次预运行中。只从不同 PM 的真实开工选取下一次中断。"""
    progress, duration = spec
    prior = case["faults"]
    found = 0
    for event, _ in reference(case, config, max_steps=1800):
        if event["event"] != "processing_started":
            continue
        pm = event["device_id"]
        actual_stage = 1 if int(pm[2:]) <= 4 else 2
        if stage is not None and actual_stage != stage:
            continue
        opened, processing = event["time"], event["duration_s"]
        start = opened + (progress * processing + 50) // 100
        if prior and (pm == prior[0][0] or start <= prior[0][1]):
            continue
        found += 1
        if found != rank:
            continue
        earliest = earliest_pm_start(case, pm)
        if not earliest <= opened < start < opened + processing:
            raise ValueError("故障时间必须严格落在加工中")
        return dict(pm=pm, wafer_id=event["wafer_id"], stage=actual_stage, earliest_s=earliest,
                    processing_start_s=opened, processing_time_s=processing, progress_pct=progress,
                    start_s=start, duration_s=duration, end_s=start+duration,
                    remaining_s=opened+processing-start, eligible_rank=rank)


def place(case, config, plan):
    """冻结一至两个绝对时刻。极少数提前结束或受阻的预运行改取较早开工。"""
    if case.get("faults") or any(t != 0 for _, t in case["batch"].values()):
        raise ValueError("输入须为零秒释放的无故障场景")
    stage, position, second_rank, specs = plan
    rank = position if position > 0 else max(1, -position * len(case["batch"]) // 100)
    for attempt, (first_stage, first, second) in enumerate(
            dict.fromkeys([(stage, rank, second_rank), (stage, 1, 1), (1, 1, 1)])):
        paired = dict(case, faults=[])
        records = []
        try:
            for index, spec in enumerate(specs):
                event = _select(paired, config, spec, second if index else first,
                                stage=None if index else first_stage)
                records.append(dict(event, attempt=attempt, intended_stage=stage,
                                    intended_position=position, intended_second_rank=second_rank))
                paired["faults"].append([event["pm"], event["start_s"], event["end_s"]])
            return paired, records
        except MissingProcessingEvent:
            continue
    raise ValueError("无法定位全部加工中断")


def verify(scenario, config, records):
    """按保存的全部故障重新运行。校验命中的 PM、晶圆、剩余工时、退片及累计中断。"""
    opened, hit, results = set(), set(), []
    for e, env in reference(scenario, config, max_steps=1800):
        kind = e["event"]
        if kind == "processing_started":
            opened.add((e["device_id"], e["wafer_id"], e["time"], e["duration_s"]))
        elif kind == "fault":
            if e["previous_state"] != "PROCESSING" or e["current_state"] != "AWAITING_RETURN":
                raise ValueError("故障没有打断加工")
            hit.add((e["device_id"], e["wafer_id"], e["time"]))
        elif kind == "return_required":
            i = len(results)
            r = records[i]
            key = (r["pm"], r["wafer_id"], r["start_s"])
            metrics = env.get_metrics()
            if (key not in hit or key != (e["device_id"], e["wafer_id"], e["time"])
                    or (r["pm"], r["wafer_id"], r["processing_start_s"], r["processing_time_s"]) not in opened
                    or e["stage"] != r["stage"] or e["remaining_s"] != r["remaining_s"]
                    or metrics["processing_interruptions"] != i+1):
                raise ValueError("开工、中断或强退记录与计划不一致")
            results.append(dict(r, event_index=i+1, damaged_at_hit=metrics["damaged_count"]))
            if len(results) == len(records):
                return results


def generate(job):
    source, out, row, plan = job
    original = (source / row["path"]).read_bytes()
    if sha256(original).hexdigest() != row["sha256"]:
        raise ValueError(f"生产原件校验失败 {row['path']}")
    path = out / row["path"]
    config = Path(row["config"])
    paired, records = place(json.loads(original), config, plan)
    data = (json.dumps(paired, separators=(",", ":")) + "\n").encode()
    with path.open("xb") as file:
        file.write(data)
    events = verify(path, config, records)
    result = dict(row, sha256=sha256(data).hexdigest(), case_id=path.stem,
                  original_sha256=row["sha256"], fault_count=len(events), verified=1,
                  profile="single" if len(events) == 1 else "dual")
    return result, [dict(case_id=path.stem, split=row["split"], policy=POLICY, **e) for e in events]


def _save(path, records):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def build(source=SOURCE, out=OUT, workers=6):
    if out.exists():
        raise FileExistsError(f"输出目录已存在，请使用新的 --out 目录 {out}")
    if workers < 1:
        raise ValueError("并行数须为正数")
    content = (source / "manifest.csv").read_bytes()
    if sha256(content).hexdigest() != INPUT_SHA:
        raise ValueError("请先生成完整的 V2 无故障包")
    rows = list(csv.DictReader(StringIO(content.decode("utf-8-sig"))))
    for config in {Path(row["config"]) for row in rows}:
        if sha256(config.read_bytes()).hexdigest() != CONFIG_SHA[config.name]:
            raise ValueError(f"设备配置校验失败 {config}")
    schedule = plans(rows)
    out.mkdir(parents=True)
    for split in MAX_DURATION:
        (out / split).mkdir()
    jobs = ((source, out, row, schedule[row["source_id"]]) for row in rows)
    results, events = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, audit in pool.map(generate, jobs, chunksize=2):
            results.append(row)
            events.extend(audit)
            if len(results) % 128 == 0:
                print(len(results), "cases,", len(events), "processing interruptions verified", flush=True)
    _save(out/"events.csv", events)
    _save(out/"manifest.csv", results)
    print(Counter((r["split"], r["profile"]) for r in results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    build(args.source, args.out, args.workers)


if __name__ == "__main__":
    main()
