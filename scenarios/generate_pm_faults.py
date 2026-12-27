"""为冻结的 5,120 个增量场景各生成一次 PM 加工中断，并以在线参考策略复核。"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import select_actions
from scenarios.catalog import earliest_pm_start
from visualization.policy import choose

SEED = 20261227
POLICY = "visualization.policy:choose"
SOURCE_SHA = "023f3540a9c153e72a59117eb7be39a53e76ca45defb23795d500e942a804ca8"
CONFIG_SHA = {
    "device_25_10_10_50_2_restart.json": "775a2e179ec618d3fe7863cabf17b1e2af5bf47dcfe4f46a044cf1b9ffca9815",
    "device_50_10_10_50_2_restart.json": "77bd2067a02056852c88fa1d31f4cf0c88c99cf646a4070c192c5bd20fcfcb8d",
}
DEFAULT_SOURCE = Path("outputs/v53_study/extra")
DEFAULT_OUT = Path("outputs/task1_pm_faults")


class MissingProcessingEvent(RuntimeError):
    """参考运行在所需开工或中断前终止或达到步数上限。"""


def plans(rows):
    """对来源分层打乱。验证与压力各来源的四个变体共享设计参数。"""
    rng = random.Random(SEED)
    strata = defaultdict(set)
    for r in rows:
        tag = r["tag"] if r["split"] == "train" else "paired"
        strata[r["split"], tag].add(r["source_id"])
    result = {}
    for _, sources in sorted(strata.items()):
        ids = sorted(sources)
        rng.shuffle(ids)
        for i, key in enumerate(ids):
            result[key] = (1 + i % 2, (25, 50, 75)[i // 2 % 3],
                           (100, 200, 300)[i // 6 % 3], 1 + i // 18 % 2)
    return result


def reference(scenario, config, *, max_steps=400):
    """独立环境按事件执行。策略只接收公开观测和本次的条件候选。"""
    env = make_env(scenario, config=config, check_invariants=True)
    adapter = RLAdapter(env)
    obs, info = adapter.reset(seed=SEED)
    for _ in range(max_steps):
        if info["progress"]["status"] in ("blocked", "finished"):
            break
        selected = select_actions(adapter, obs, info, choose)
        cursor = env.get_log_size()
        obs, _, _, _, info = adapter.step(selected)
        for event in env.get_logs(cursor):
            yield event, env
    raise MissingProcessingEvent(f"参考策略未在 {max_steps} 步内到达指定加工事件")


def fault_case(case, config, plan):
    """在无故障运行中选择实际开工事件，再离线锁定绝对故障区间。"""
    stage, pct, duration, order = plan
    if case.get("faults") or any(t != 0 for _, t in case["batch"].values()):
        raise ValueError("仅接受全批零秒释放的无故障输入")
    count = 0
    for e, _ in reference(case, config):
        if e["event"] != "processing_started" or (int(e["device_id"][2:]) <= 4) != (stage == 1):
            continue
        count += 1
        if count == order:
            break
    pm, started, process = e["device_id"], e["time"], e["duration_s"]
    lower = earliest_pm_start(case, pm)
    start = started + (process * pct + 50) // 100
    if not lower <= started < start < started + process:
        raise ValueError(f"故障时刻超出加工区间 {e}")
    audit = dict(policy=POLICY, stage=stage, pm=pm, wafer_id=e["wafer_id"], earliest_s=lower,
                 processing_start_s=started, processing_time_s=process, progress_pct=pct,
                 start_s=start, duration_s=duration, end_s=start + duration,
                 remaining_s=started + process - start, processing_order=order)
    return dict(case, faults=[[pm, start, start + duration]]), audit


def verify(scenario, config, audit):
    """对保存的故障样本重新运行同一策略，核验开工、故障前状态、强退和剩余工时。"""
    target = audit["pm"], audit["wafer_id"]
    opened = hit = False
    for e, env in reference(scenario, config):
        if (e.get("device_id"), e.get("wafer_id")) != target:
            continue
        if e["event"] == "processing_started":
            opened = e["time"] == audit["processing_start_s"] and e["duration_s"] == audit["processing_time_s"]
        if e["event"] == "fault":
            hit = (opened and e["time"] == audit["start_s"] and e["previous_state"] == "PROCESSING"
                   and e["current_state"] == "AWAITING_RETURN")
        if e["event"] == "return_required":
            metrics = env.get_metrics()
            if not (hit and e["time"] == audit["start_s"] and e["stage"] == audit["stage"]
                    and e["remaining_s"] == audit["remaining_s"] and metrics["processing_interruptions"] == 1):
                raise ValueError(f"加工中断核对失败 {e}")
            return metrics["damaged_count"]


def generate(job):
    source, out, row, plan = job
    original = (source / row["path"]).read_bytes()
    if sha256(original).hexdigest() != row["sha256"]:
        raise ValueError(f"原件摘要不符 {row['path']}")
    case = json.loads(original)
    cfg = Path(row["config"])
    target = out / row["path"]
    try:
        paired, audit = fault_case(case, cfg, plan)
        with target.open("xb") as f:
            f.write((json.dumps(paired, separators=(",", ":")) + "\n").encode())
        damaged = verify(target, cfg, audit)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{row['path']} 生成或核验失败，{error}") from error
    return dict(row, sha256=sha256(target.read_bytes()).hexdigest(), case_id=target.stem,
                original_path=row["path"], original_sha256=row["sha256"], **audit,
                verified=1, damaged_at_hit=damaged)


def build(source, out, workers):
    if out.exists():
        raise FileExistsError(f"{out} 已存在，请使用新的 --out 目录")
    if workers < 1:
        raise ValueError("--workers 须为正整数")
    manifest = source / "manifest.csv"
    if not manifest.is_file() or sha256(manifest.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError(f"请准备原 5,120 个无故障增量场景及清单 {manifest}")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for cfg in sorted({Path(r["config"]) for r in rows}):
        if sha256(cfg.read_bytes()).hexdigest() != CONFIG_SHA[cfg.name]:
            raise ValueError(f"请恢复增量包原始设备配置 {cfg}")
    schedule = plans(rows)
    out.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation", "stress"):
        (out / split).mkdir()
    jobs = ((source, out, r, schedule[r["source_id"]]) for r in rows)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(generate, jobs, chunksize=4):
            results.append(row)
            if len(results) % 256 == 0:
                print(len(results), "/", len(rows), "interruptions verified", flush=True)
    with (out / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(Counter(r["pm"] for r in results), Counter(r["stage"] for r in results))
    print("manifest SHA-256", sha256((out / "manifest.csv").read_bytes()).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="无故障增量包目录")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="尚未存在的目标目录")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    args = parser.parse_args(argv)
    try:
        build(args.source, args.out, args.workers)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
