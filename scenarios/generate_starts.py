"""从训练集无故障示范重放中间决策点，按历史动作恢复独立的 RL 环境。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from evaluation.scenario import make_env, unique_object
from rl_adapter import RLAdapter
from run_simulation import select_actions


DEMOS = Path("outputs/v53_study/demos_256/demos.jsonl.gz")
DEFAULT_ROOT = Path("outputs/task1_starts")
PARTS = 10


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def _digest(data):
    return sha256(data).hexdigest()


def _json(data):
    return json.loads(data, object_pairs_hook=unique_object)


def _input(ep, field, repo):
    """调用方先按训练编号核对路径，这里按示范记录核对原始字节。"""
    base = repo.resolve(strict=True)
    path = base / ep[field]
    if path.resolve(strict=True) != path:
        raise ValueError("训练输入不可通过链接跳转")
    data = path.read_bytes()
    if _digest(data) != ep[field + "_sha256"]:
        raise ValueError(f"{ep['source_id']} 的 {field} 输入摘要不符")
    return data.decode("utf-8")


def _source(ep, repo):
    source = ep["source_id"]
    if not re.fullmatch("train_[0-9]{4}", source) or ep["scenario"] not in {
        f"outputs/v53_study/extra/train/{source}_{tag}.json" for tag in ("control", "vary")
    }:
        raise ValueError("仅接受增量训练场景")
    scenario = _input(ep, "scenario", repo)
    capacity = 25 if len(_json(scenario)["batch"]) <= 25 else 50
    if ep["config"] != f"data/dataset/v53_local/config/device_{capacity}_10_10_50_2_restart.json":
        raise ValueError("训练场景设备配置路径与片数不符")
    return dict(source_id=source, case_id=Path(ep["scenario"]).stem, policy=ep["policy"],
                seed=ep["seed"], scenario_json=scenario, config_json=_input(ep, "config", repo))


def _reset(record):
    scenario, config = (_json(record[k + "_json"]) for k in ("scenario", "config"))
    if not isinstance(scenario, dict) or scenario.get("faults", []) != []:
        raise ValueError("只接受无故障训练场景")
    if not isinstance(config, dict):
        raise ValueError("需要内嵌设备配置")
    env = make_env(scenario, config=config, check_invariants=True)
    pm = env.get_rules()["PM"]
    if (pm["clean_s"], pm["residence_limit_s"]) != (50, 30):
        raise ValueError("清洁或驻留约束不符")
    adapter = RLAdapter(env, auto_wait=True)
    obs, info = adapter.reset(seed=record["seed"])
    return adapter, obs, info


def _decision(adapter, obs, info, expected):
    """验证示范实际用过的条件掩码、候选顺序、前缀和选择。"""
    heads = {}

    def verify(o, actor, rows, mask, prefix):
        index = expected["heads"][actor]["candidate_id"]
        heads[actor] = dict(commands=[list(r["command"]) for r in rows],
                            mask=mask, prefix=prefix, candidate_id=index, probability=1)
        return index

    joint = select_actions(adapter, obs, info, verify)
    if heads != expected["heads"] or info["time"] != expected["time"]:
        raise ValueError("示范时刻、候选或条件掩码不符")
    return joint


def eligible_start(obs, info):
    """在制非空，至少一个头有两项合法候选且能立即进行实质交接。"""
    if not obs["W"]:
        return False
    for actor, rows in info["candidates"].items():
        mask = info["action_mask"][actor]
        if sum(mask) > 1 and any(ok and r["action_type"] not in ("WAIT", "ROTATE")
                                 for r, ok in zip(rows, mask, strict=True)):
            return True
    return False


def _snapshot(adapter, obs, info, keys, step):
    # 仅保留与 reset 相同的公开字段，避免把上一时段增量记入新回合。
    return dict(step=step, obs=obs, info={k: info[k] for k in keys}, metrics=adapter.env.get_metrics())


def _replay(ep, record):
    adapter, obs, info = _reset(record)
    keys = tuple(info)
    n = len(ep["steps"])
    prefix, best = [], {}
    for i, expected in enumerate(ep["steps"]):
        joint = _decision(adapter, obs, info, expected)
        part = PARTS * i // n
        distance = abs(2 * PARTS * i - (2 * part + 1) * n)
        if i and (part not in best or distance < best[part][0]) and eligible_start(obs, info):
            best[part] = distance, _snapshot(adapter, obs, info, keys, i)
        time = info["time"]
        obs, _, done, blocked, info = adapter.step(joint)
        if blocked or done != (i + 1 == n) or info["dt"] != expected["dt"]:
            raise ValueError(f"{record['source_id']} 在第 {i + 1} 步重放不符")
        prefix.append(dict(time=time, joint=joint, dt=info["dt"]))
    metrics = adapter.env.get_metrics()
    if metrics != ep["metrics"] or not metrics["all_successful"] or metrics["residence_violation_count"]:
        raise ValueError("示范完工核验未通过")
    if len(best) != PARTS:
        raise ValueError(f"{record['source_id']} 部分区间没有合适的在制决策点")
    record["prefix"] = prefix[:best[PARTS - 1][1]["step"]]
    record["snapshots"] = {f"{record['source_id']}_{i + 1:02}": best[i][1] for i in range(PARTS)}


def _row(record, start_id, snapshot, digest):
    metrics = snapshot["metrics"]
    return dict(start_id=start_id, source_id=record["source_id"], policy=record["policy"],
                time_s=snapshot["info"]["time"], step=snapshot["step"], total_wafers=metrics["total"],
                completed=metrics["completed"], wip=len(snapshot["obs"]["W"]),
                case_id=record["case_id"], seed=record["seed"],
                scenario_sha256=_digest(record["scenario_json"].encode()),
                config_sha256=_digest(record["config_json"].encode()),
                snapshot_sha256=_digest(_encode(snapshot)), record_sha256=digest)


def _generate(line, *, root, repo):
    ep = _json(line)
    record = _source(ep, repo)
    _replay(ep, record)
    data = gzip.compress(_encode(record), compresslevel=6, mtime=0)
    path = root / "records" / (record["source_id"] + ".json.gz")
    with path.open("xb") as f:
        f.write(data)
    digest = _digest(data)
    return [_row(record, key, snap, digest) for key, snap in record["snapshots"].items()], len(ep["steps"])


def build(root=DEFAULT_ROOT, *, demos=DEMOS, repo=Path("."), workers=3):
    """写入新目录。全部来源重放成功后才创建清单。"""
    root, demos = Path(root), Path(demos)
    if root.exists():
        raise FileExistsError(f"目标目录已存在，请指定新目录 {root}")
    if not demos.is_file() or workers < 1:
        raise ValueError("请提供本地示范文件和正整数进程数")
    (root / "records").mkdir(parents=True)
    generate = partial(_generate, root=root, repo=Path(repo))
    rows, steps = [], 0
    with gzip.open(demos, "rb") as f, ProcessPoolExecutor(max_workers=workers) as pool:
        results = map(generate, f) if workers == 1 else pool.map(generate, f)
        for i, (group, count) in enumerate(results, 1):
            rows.extend(group)
            steps += count
            if i % 10 == 0:
                print(f"{i} sources, {len(rows)} starts, {steps} decisions verified", flush=True)
    if not rows:
        raise ValueError("示范文件为空")
    with (root / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows) // PARTS} sources, {len(rows)} starts, {steps} decisions verified")


def _read_start(root, start_id):
    if not isinstance(start_id, str) or not re.fullmatch("train_[0-9]{4}_(0[1-9]|10)", start_id):
        raise ValueError("训练起点编号无效")
    source = start_id.rsplit("_", 1)[0]
    root = Path(root).resolve(strict=True)
    manifest = root / "manifest.csv"
    path = root / "records" / (source + ".json.gz")
    if manifest.resolve(strict=True) != manifest:
        raise ValueError("起点数据不可通过链接跳转")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["start_id"] == start_id]
    if len(rows) != 1 or rows[0]["source_id"] != source:
        raise ValueError("清单中未找到唯一对应的训练起点")
    if path.resolve(strict=True) != path:
        raise ValueError("起点数据不可通过链接跳转")
    data = path.read_bytes()
    digest = _digest(data)
    if digest != rows[0]["record_sha256"]:
        raise ValueError("训练起点文件摘要不符")
    record = _json(gzip.decompress(data))
    snapshot = record["snapshots"][start_id]
    row = _row(record, start_id, snapshot, digest)
    if {k: str(v) for k, v in row.items()} != rows[0]:
        raise ValueError("训练起点、输入或快照与清单不符")
    return record, snapshot


def restore_start(root, start_id):
    """新建环境并只重放指定决策前的动作。返回 adapter、实时观测、与 reset 同字段的 info。"""
    record, snapshot = _read_start(root, start_id)
    step = snapshot["step"]
    if type(step) is not int or not 0 < step <= len(record["prefix"]):
        raise ValueError("训练起点的历史动作长度无效")
    adapter, obs, info = _reset(record)
    keys = tuple(info)
    for action in record["prefix"][:step]:
        ids = action["joint"]
        joint = select_actions(adapter, obs, info, lambda o, actor, rows, mask, prefix: ids[actor])
        if action["time"] != info["time"] or joint != ids:
            raise ValueError("历史联合动作或决策时刻不符")
        obs, _, done, blocked, info = adapter.step(joint)
        if done or blocked or info["dt"] != action["dt"]:
            raise ValueError("历史动作重放提前终止或推进时长不符")
    live = _snapshot(adapter, obs, info, keys, step)
    if _encode(live) != _encode(snapshot):
        raise ValueError("环境重放结果与起点快照不符")
    return adapter, obs, live["info"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--demos", type=Path, default=DEMOS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    build(args.out, demos=args.demos, workers=args.workers)


if __name__ == "__main__":
    main()
