"""任务一训练集 PM 故障恢复示范。只重放已选起点之前的历史，按现场重新决策。"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from functools import partial
import gzip
from importlib import import_module
import json
from pathlib import Path
import re

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import select_actions
from scenarios.generate_starts import _decision, _digest, _encode, _json, _row, _snapshot
from visualization.baselines import spt
from visualization.policy import choose

DEFAULT_ROOT = Path("outputs/task1_recovery")
PM_ROOT = Path("outputs/task1_pm_v2")
BASE_ROOT = Path("outputs/task1_extra_v2")
SCHEMA = "task1-recovery-v1"
LIMIT = 2800


def _read(root, relative):
    path = Path(root).resolve(strict=True) / relative
    if path.resolve(strict=True) != path:
        raise ValueError("不允许通过链接跳转数据路径")
    return path.read_bytes()


def _inputs(base, pm, repo, count):
    """先固定编号，再按相对路径和原始摘要核对配对关系。"""
    with (base / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        training = [r for r in csv.DictReader(f) if r["split"] == "train"]
    index = {r["source_id"]: r for r in training}
    if len(training) != len(index) or not 1 <= count <= len(index):
        raise ValueError("训练来源重复或数量不足")
    for i in range(count):
        source = f"train_{i:04}"
        row = index.get(source)
        if not row or row["tag"] not in ("control", "vary"):
            raise ValueError(f"缺少训练来源 {source}")
        case = source + "_" + row["tag"]
        relative = f"train/{case}.json"
        if row["path"] != relative:
            raise ValueError("无效训练路径")
        normal, raw = _read(base, relative), _read(pm, relative)
        d = _json(raw)
        if _digest(normal) != row["sha256"] or _encode(dict(d, faults=[])) != _encode(_json(normal)):
            raise ValueError(f"{case} 与无故障原件不符")
        capacity = 25 if len(d["batch"]) <= 25 else 50
        cfg = f"data/dataset/v53_local/config/device_{capacity}_10_10_50_2_restart.json"
        if row["config"] != cfg:
            raise ValueError("设备配置与训练批次不符")
        yield dict(schema=SCHEMA, source_id=source, case_id=case, seed=0,
                   scenario_json=raw.decode(), config_json=_read(repo, cfg).decode())


def _reset(record):
    source = record["source_id"]
    if (record["schema"] != SCHEMA or not re.fullmatch("train_[0-9]{4}", source)
            or record["case_id"] not in (source + "_control", source + "_vary")):
        raise ValueError("只接受训练集恢复记录")
    case, config = (_json(record[key + "_json"]) for key in ("scenario", "config"))
    faults = case.get("faults")
    if (not isinstance(config, dict) or not isinstance(faults, list) or len(faults) not in (1, 2)
            or any(not isinstance(f, list) or len(f) != 3 or not isinstance(f[0], str)
                   or not re.fullmatch("PM[1-9]", f[0])
                   for f in faults)):
        raise ValueError("需要内嵌设备配置及一至两次 PM 故障")
    env = make_env(case, config=config, check_invariants=True)
    pm = env.get_rules()["PM"]
    if (pm["clean_s"], pm["residence_limit_s"], pm["processing_fault"]) != (50, 30, "restart"):
        raise ValueError("清洁、驻留或重投规则不符")
    adapter = RLAdapter(env, auto_wait=True)
    obs, info = adapter.reset(seed=record["seed"])
    return adapter, obs, info


def _audit(logs, steps):
    """逐片核对中断、实际回盒、发出重投、同工序重新开工，允许同片重复中断。"""
    times = [s["time"] for s in steps]
    pending, chains, marks = {}, [], defaultdict(set)
    for e in logs:
        event, wafer, time = e["event"], e.get("wafer_id"), e["time"]
        if event == "return_required":
            chain = dict(wafer=wafer, stage=e["stage"], pm=e["device_id"], interrupt_s=time)
            pending[wafer] = chain
            chains.append(chain)
            phase = "interrupt"
        elif event == "fault_returned":
            pending[wafer]["returned_s"] = time
            phase = "returned"
        elif event.startswith("RELOAD"):
            chain = pending[wafer]
            if chain["returned_s"] > time:
                raise ValueError("重投早于回盒")
            chain["reload_s"] = time
            phase = "reload"
        elif event == "processing_started" and wafer in pending:
            chain = pending.pop(wafer)
            stage = 1 if int(e["device_id"][2:]) <= 4 else 2
            if chain["stage"] != stage or chain["reload_s"] >= time:
                raise ValueError("重投工序或开工顺序错误")
            chain.update(restart_s=time, restart_pm=e["device_id"])
            phase = "restart"
        elif event == "recovery":
            phase = "recovery"
        else:
            continue
        # 自动等待可能合并普通事件，取第一个已观察到该变化的决策点。
        i = bisect_left(times, time)
        if 0 < i < len(steps):
            marks[i].add(phase)
    return chains, {i: "+".join(sorted(tags)) for i, tags in sorted(marks.items())}


def _rollout(record, policy):
    a, obs, info = _reset(record)
    steps = []

    def capture(o, actor, rows, mask, prefix):
        index = policy(o, actor, rows, mask, prefix)
        heads[actor] = dict(commands=[list(r["command"]) for r in rows], mask=mask,
                            prefix=prefix, candidate_id=index, probability=1)
        return index

    status, error = "step_limit", ""
    for _ in range(LIMIT):
        if info["progress"]["status"] == "blocked":
            a.step({})
            status = "blocked"
            break
        heads, time = {}, info["time"]
        try:
            joint = select_actions(a, obs, info, capture)
        except Exception as exc:
            status, error = "error", repr(exc)
            break
        obs, _, done, blocked, info = a.step(joint)
        steps.append(dict(time=time, dt=info["dt"], heads=heads))
        if done or blocked:
            status = "finished" if done else "blocked"
            break
    m = a.env.get_metrics()
    chains, marks = _audit(a.env.get_logs(), steps)
    reopened = sum("restart_s" in c for c in chains)
    good = (status == "finished" and m["all_successful"] and not m["residence_violation_count"]
            and not m["damaged_count"])
    ok = good and 0 < reopened == len(chains) == m["processing_interruptions"] == m["fault_returns"]
    name = f"{policy.__module__}:{policy.__name__}"
    row = dict(source_id=record["source_id"], case_id=record["case_id"], policy=name, status=status,
               successful=good, eligible=ok, selected=False, steps=len(steps), restarted=reopened,
               fault_count=len(_json(record["scenario_json"])["faults"]),
               error=error, scenario_sha256=_digest(record["scenario_json"].encode()),
               config_sha256=_digest(record["config_json"].encode()),
               **{k: v for k, v in m.items() if k != "pm_utilization"})
    return row, dict(record, steps=steps, policy=name, metrics=m, chains=chains), marks


def _advance(a, obs, info, frame, last):
    joint = _decision(a, obs, info, frame)
    obs, _, done, blocked, info = a.step(joint)
    if blocked or done != last or info["dt"] != frame["dt"]:
        raise ValueError(f"恢复示范在 {frame['time']} 秒的推进时长或结束边界不符")
    return obs, info


def _replay(record, *, marks=None, stop=None):
    """整批复核或按决策序号截断。单点恢复不校验、选择或执行后续动作。"""
    a, obs, info = _reset(record)
    keys = tuple(info)
    steps = record["steps"]
    if stop is not None and (type(stop) is not int or not 0 < stop < len(steps)):
        raise ValueError("恢复起点不在决策序列内")
    for i in range(len(steps) if stop is None else stop):
        if marks is not None and i in marks:
            sid = f"{record['source_id']}_r{len(record['snapshots']) + 1:02}"
            record["snapshots"][sid] = dict(_snapshot(a, obs, info, keys, i), phase=marks[i])
        obs, info = _advance(a, obs, info, steps[i], i + 1 == len(steps))
    if stop is None:
        if (a.env.get_metrics() != record["metrics"]
                or _audit(a.env.get_logs(), steps) != (record["chains"], marks)):
            raise ValueError("恢复示范的最终指标或中断履历不符")
    return a, obs, {k: info[k] for k in keys}


def _entry(record, sid, snapshot, digest):
    return dict(_row(record, sid, snapshot, digest), phase=snapshot["phase"])


def _produce(record, *, out, policies):
    results = [_rollout(record, p) for p in policies]
    if not any(r["eligible"] for r, _, _ in results) and spt not in policies:
        results.append(_rollout(record, spt))
    rows = [r for r, _, _ in results]
    candidates = [item for item in results if item[0]["eligible"]]
    if not candidates:
        return rows, []
    row, best, marks = min(candidates, key=lambda item: item[0]["makespan_s"])
    best["snapshots"] = {}
    _replay(best, marks=marks)
    data = gzip.compress(_encode(best), compresslevel=4, mtime=0)
    with (out / "records" / (best["source_id"] + ".json.gz")).open("xb") as f:
        f.write(data)
    row["selected"] = True
    digest = _digest(data)
    return rows, [_entry(best, sid, s, digest) for sid, s in best["snapshots"].items()]


def _read_record(root, start_id):
    if not isinstance(start_id, str) or not re.fullmatch("train_[0-9]{4}_r[0-9]{2}", start_id):
        raise ValueError("恢复起点编号无效")
    source = start_id.rsplit("_", 1)[0]
    text = _read(root, "manifest.csv").decode("utf-8-sig")
    rows = [r for r in csv.DictReader(text.splitlines()) if r["start_id"] == start_id]
    if len(rows) != 1 or rows[0]["source_id"] != source:
        raise ValueError("未找到唯一匹配的训练起点")
    raw = _read(root, f"records/{source}.json.gz")
    digest = _digest(raw)
    if digest != rows[0]["record_sha256"]:
        raise ValueError("恢复记录摘要不符")
    record = _json(gzip.decompress(raw))
    snapshot = record["snapshots"][start_id]
    entry = _entry(record, start_id, snapshot, digest)
    if {k: str(v) for k, v in entry.items()} != rows[0]:
        raise ValueError("恢复清单或快照摘要不符")
    return record, snapshot


def iter_demonstration(root, source_id):
    """按来源还原整批行为克隆样本，依次返回当前观测、候选和当步标签。"""
    record, _ = _read_record(root, f"{source_id}_r01")
    a, obs, info = _reset(record)
    for i, frame in enumerate(record["steps"], 1):
        current = obs, info["candidates"], frame["heads"]
        obs, info = _advance(a, obs, info, frame, i == len(record["steps"]))
        yield current
    if a.env.get_metrics() != record["metrics"]:
        raise ValueError("恢复示范最终指标不符")


def restore_recovery(root, start_id):
    """核对清单和记录，从零重放到指定恢复现场，返回新适配器及当前观测、候选。"""
    record, snapshot = _read_record(root, start_id)
    a, obs, info = _replay(record, stop=snapshot["step"])
    live = dict(_snapshot(a, obs, info, tuple(info), snapshot["step"]), phase=snapshot["phase"])
    if _encode(live) != _encode(snapshot):
        raise ValueError("恢复现场与起点快照不一致")
    return a, obs, info


def _table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(out=DEFAULT_ROOT, *, base=BASE_ROOT, pm=PM_ROOT, repo=Path("."), count=128,
          workers=4, policies=(choose,)):
    """先按数字编号固定训练来源。策略从调用参数传入，清单字段不用于加载策略。"""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"请指定尚不存在的目录，当前为 {out}")
    if workers < 1 or not policies:
        raise ValueError("需要至少一个策略和一个工作进程")
    inputs = list(_inputs(Path(base), Path(pm), Path(repo), count))
    (out / "records").mkdir(parents=True)
    produce = partial(_produce, out=out, policies=policies)
    details, starts = [], []
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        for i, (rows, samples) in enumerate((pool.map if pool else map)(produce, inputs), 1):
            details.extend(rows)
            starts.extend(samples)
            if i % 8 == 0:
                print(i, "sources", len(starts), "starts", flush=True)
    _table(out / "details.csv", details)
    chosen = [r for r in details if r["selected"]]
    summary = dict(schema=SCHEMA, sources=count, selected=len(chosen), skipped=count - len(chosen),
                   steps=sum(r["steps"] for r in chosen), interruptions=sum(r["restarted"] for r in chosen),
                   starts=len(starts), phases=Counter(r["phase"] for r in starts),
                   policies=Counter(r["policy"] for r in chosen))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not starts:
        raise ValueError("没有合格的实际中断恢复示范，请核对 details.csv")
    _table(out / "manifest.csv", starts)
    print(summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--base", type=Path, default=BASE_ROOT)
    parser.add_argument("--pm", type=Path, default=PM_ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--expert", help="另一个可信的在线策略 模块:函数")
    args = parser.parse_args(argv)
    policies = [choose]
    if args.expert:
        module, name = args.expert.split(":")
        policies.append(getattr(import_module(module), name))
    build(args.out, base=args.base, pm=args.pm, workers=args.workers, count=args.count, policies=policies)


if __name__ == "__main__":
    main()
