"""静态审计无故障原件、V2 故障场景及在线参考策略生成的中断记录。"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from scenarios import generate_pm_v2 as generator
from scenarios.catalog import DatasetCatalog, MAX_DURATION, earliest_pm_start
from scenarios.generate_extra import signature


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        _require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                 f"{path} 表头为空或重复")
        rows = list(reader)
    _require(rows and all(None not in r and None not in r.values() for r in rows), f"{path} 缺行或列数错误")
    return rows


def _check_configs(rows):
    for cfg in {Path(r["config"]) for r in rows}:
        _require(sha256(cfg.read_bytes()).hexdigest() == generator.CONFIG_SHA[cfg.name], f"{cfg} 配置摘要不符")


def _check_events(row, case, events, plan):
    """对照冻结计划、实际工时、绝对起止时刻，逐项重算两个中断的可行区间。"""
    cid, split = row["case_id"], row["split"]
    intended, position, second, specs = plan
    count = len(specs)
    _require(len(events) == len(case["faults"]) == int(row["fault_count"]) == count
             and row["profile"] == {1: "single", 2: "dual"}[count] and row["verified"] == "1",
             f"{cid} 计划、场景、核验记录的故障数量或类型不一致")
    n = len(case["batch"])
    rank = position if position > 0 else max(1, -position * n // 100)
    attempts = list(dict.fromkeys([(intended, rank, second), (intended, 1, 1), (1, 1, 1)]))
    attempt = int(events[0]["attempt"])
    _require(0 <= attempt < len(attempts), f"{cid} 重试编号错误")
    first_stage, first_rank, second_rank = attempts[attempt]
    targets, previous, damaged = set(), 0, 0
    for i, (event, fault, spec) in enumerate(zip(events, case["faults"], specs, strict=True), 1):
        pm, start, end = fault
        pct, duration = spec
        key = f"{cid} 第 {i} 次故障"
        _require(pm not in targets and start > previous and 15 <= end - start <= MAX_DURATION[split],
                 f"{key} 目标腔重复、开始时间乱序或时长越界")
        targets.add(pm)
        previous = start
        stage = 1 if int(pm[2:]) <= 4 else 2
        wafer = event["wafer_id"]
        _require(wafer in case["batch"] and (i == 2 or stage == first_stage), f"{key} 晶圆或工序错误")
        recipe = case["batch"][wafer][0]
        process = case["recipes"][recipe][int(pm[2:]) - 1]
        opened = int(event["processing_start_s"])
        lower = earliest_pm_start(case, pm)
        _require(lower <= opened < start < opened + process and start == opened + (pct * process + 50) // 100
                 and 10 <= pct <= 90 and end == start + duration, f"{key} 加工窗口、进度或停机时长错误")
        expected = dict(case_id=cid, split=split, policy=generator.POLICY, event_index=i, pm=pm,
                        stage=stage, earliest_s=lower, processing_time_s=process, progress_pct=pct,
                        start_s=start, end_s=end, duration_s=duration, remaining_s=opened + process - start,
                        attempt=attempt, intended_stage=intended, intended_position=position,
                        intended_second_rank=second, eligible_rank=first_rank if i == 1 else second_rank)
        for field, value in expected.items():
            _require(event[field] == str(value), f"{key} 的 {field} 与计划或场景不符")
        now = int(event["damaged_at_hit"])
        _require(damaged <= now < n, f"{key} 累计判损数无效")
        damaged = now


def _summary(groups):
    """每批只在末次中断时读取一次累计判损数；每次停机各计一次时长。"""
    events = [e for g in groups for e in g]
    durations = [int(e["duration_s"]) for e in events]
    overlaps = [min(int(g[0]["end_s"]), int(g[1]["end_s"])) - int(g[1]["start_s"])
                for g in groups if len(g) == 2]
    bands = [(15, 60), (61, 180), (181, 300), (301, 480), (481, 540), (541, 600)]
    return dict(
        cases=len(groups), single=len(groups) - len(overlaps), dual=len(overlaps), events=len(events),
        dual_overlapping=sum(t > 0 for t in overlaps), overlap_seconds=sum(max(0, t) for t in overlaps),
        dual_cross_stage=sum(len(g) == 2 and g[0]["stage"] != g[1]["stage"] for g in groups),
        pm=Counter(e["pm"] for e in events), stage=Counter(e["stage"] for e in events),
        fallback_cases=sum(int(g[0]["attempt"]) > 0 for g in groups),
        damaged_cases_at_first_hit=sum(int(g[0]["damaged_at_hit"]) > 0 for g in groups),
        damaged_cases_at_last_hit=sum(int(g[-1]["damaged_at_hit"]) > 0 for g in groups),
        damaged_wafers_at_last_hit=sum(int(g[-1]["damaged_at_hit"]) for g in groups),
        start_range_s=[min(int(e["start_s"]) for e in events), max(int(e["start_s"]) for e in events)],
        min_after_earliest_s=min(int(e["start_s"]) - int(e["earliest_s"]) for e in events),
        duration_s=dict(min=min(durations), max=max(durations), distinct=len(set(durations)),
                        mean=round(mean(durations), 3), median=median(durations),
                        bands={f"{lo}-{hi}": sum(lo <= t <= hi for t in durations) for lo, hi in bands},
                        old_100_200_300=sum(t in (100, 200, 300) for t in durations)),
    )


def _check_strata(groups):
    """独立检查各划分和变体内双故障占比及每个故障位置的时长档位。"""
    for (split, tag), items in groups.items():
        dual = len(items) * 3 // 4 if split == "stress" else len(items) // 2
        _require(sum(len(g) == 2 for g in items) == dual, f"{split}/{tag} 双故障占比错误")
        bands = [60, 180, 300, MAX_DURATION[split]]
        cycle = [0, 1, 2, 3]
        if split == "stress":
            bands, cycle = [60, 180, 300, 480, 600], [0, 1, 2, 3, 4, 4]
        for count in (1, 2):
            subset = [g for g in items if len(g) == count]
            expected = Counter(cycle[i % len(cycle)] for i in range(len(subset)))
            for j in range(count):
                observed = Counter(sum(int(g[j]["duration_s"]) > hi for hi in bands) for g in subset)
                _require(observed == expected, f"{split}/{tag} 第 {j+1} 次停机时长分层错误")


def audit(source=generator.SOURCE, faults=generator.OUT):
    """核对全部原件及故障文件。沿用公开目录的逐文件摘要检查，不重新推演策略。"""
    digest = sha256((source / "manifest.csv").read_bytes()).hexdigest()
    _require(digest == generator.INPUT_SHA, "V2 无故障原件清单摘要不符")
    originals = _read_csv(source / "manifest.csv")
    paired = _read_csv(faults / "manifest.csv")
    logs = defaultdict(list)
    for event in _read_csv(faults / "events.csv"):
        logs[event["case_id"]].append(event)
    normal, pm = DatasetCatalog(source), DatasetCatalog(faults, pm_faults=True)
    train = tuple(Path(r["path"]).stem for r in originals if r["split"] == "train")
    _require(normal.train_ids() == pm.train_ids() == train, "训练索引混入留出场景或缺少训练场景")
    paths = {r["path"] for r in originals}
    _require(len(paths) == len(originals) == len(paired), "原件重复或配对行数不符")
    for root in (source, faults):
        files = {p.relative_to(root).as_posix() for split in MAX_DURATION for p in (root/split).glob("*.json")}
        _require(files == paths, f"{root} 场景文件与清单不符")
    _check_configs(originals)
    schedule = generator.plans(originals)
    templates, sources = {}, {}
    by_split, strata = defaultdict(list), defaultdict(list)
    for original, row in zip(originals, paired, strict=True):
        cid, split, sid = row["case_id"], row["split"], row["source_id"]
        _require(cid == Path(original["path"]).stem and row["original_sha256"] == original["sha256"]
                 and all(row[k] == v for k, v in original.items() if k != "sha256"), f"{cid} 原件关联不符")
        a = normal.detail(cid)["scenario"]
        b = pm.detail(cid)["scenario"]
        # 不能单用字典相等判断，输入的配方与片号顺序也影响决策。
        _require(json.dumps(a) == json.dumps(dict(b, faults=[])), f"{cid} 除故障外的输入或顺序改变")
        template = signature(a["recipes"], dict.fromkeys(a["recipes"], 1))
        _require(sources.setdefault(sid, split) == split and templates.setdefault(template, sid) == sid,
                 f"{cid} 跨来源复用工时模板或同源跨划分")
        events = logs.pop(cid, [])
        _check_events(row, b, events, schedule[sid])
        by_split[split].append(events)
        strata[split, row["tag"]].append(events)
    _require(not logs, "events.csv 包含未列入场景清单的记录")
    _check_strata(strata)
    return dict(scope="静态核对原件、计划与参考策略中断记录，未重跑调度或验收整批完工",
                source_manifest_sha256=digest, manifest_sha256=sha256((faults/"manifest.csv").read_bytes()).hexdigest(),
                events_sha256=sha256((faults/"events.csv").read_bytes()).hexdigest(),
                sources=len(sources), training_ids=len(train), independent_templates=len(templates),
                total=_summary([group for groups in by_split.values() for group in groups]),
                splits={split: _summary(groups) for split, groups in by_split.items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=generator.SOURCE)
    p.add_argument("--faults", type=Path, default=generator.OUT)
    p.add_argument("--out", type=Path, help="尚未存在的 JSON 文件，省略则输出到标准输出")
    args = p.parse_args(argv)
    try:
        result = json.dumps(audit(args.source, args.faults), ensure_ascii=False, indent=2)
        if args.out is None:
            print(result)
        else:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(result + "\n")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
