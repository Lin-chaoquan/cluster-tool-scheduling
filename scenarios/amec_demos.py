"""将任务一训练示范逐步重放为 AMEC 的监督学习样本。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import islice
from pathlib import Path
import re

from evaluation.task1_profiles import profile
from scenarios import generate_recovery as recovery
from scenarios import generate_starts as starts
from scenarios.start_index import start_index
from simulator.actions import ACTUATOR_IDS


def _train_id(source):
    if not isinstance(source, str) or not re.fullmatch(r"train_[0-9]{4}", source):
        raise ValueError("示范只接受 train_XXXX 来源")
    return source


def _normal_input(ep, repo, catalog):
    if catalog is None:
        return starts._source(ep, repo)
    source = ep["source_id"]
    case = Path(ep["scenario"]).stem
    if case not in (source + "_control", source + "_vary"):
        raise ValueError("普通示范来源与训练场景编号不符")
    record = {"seed": ep["seed"], "case_id": case}
    for key, path in (("scenario", catalog.path(case)), ("config", catalog.config(case))):
        data = path.read_bytes()
        if starts._digest(data) != ep[key + "_sha256"]:
            raise ValueError(f"{case} 的 {key} 输入摘要不符")
        record[key + "_json"] = data.decode("utf-8")
    return record


def _episodes(package, source_id, repo, catalog):
    """按生产来源读取一次完整示范，不能按恢复快照重复计数。"""
    if package.is_dir():
        if source_id is None:
            ids = dict.fromkeys(_train_id(r["source_id"]) for r in start_index(package).values())
        else:
            ids = [source_id]
        for source in ids:
            record, _ = recovery._read_record(package, source + "_r01")
            yield record, record
        return

    seen = set()
    with gzip.open(package, "rb") as f:
        for line in f:
            ep = starts._json(line)
            source = _train_id(ep["source_id"])
            if source_id is not None and source != source_id:
                continue
            if source in seen:
                raise ValueError(f"示范来源重复 {source}")
            seen.add(source)
            yield ep, _normal_input(ep, repo, catalog)
            if source_id is not None:
                return


def _episode_rows(ep, record, pm):
    adapter, obs, info = recovery._reset(record) if pm else starts._reset(record)
    steps, metrics = ep["steps"], ep["metrics"]
    if (not steps or not metrics["all_successful"] or metrics["damaged_count"]
            or metrics["residence_violation_count"]):
        raise ValueError("仅接受整批合格的示范")
    pending = set()
    for i, step in enumerate(steps):
        candidates = info["candidates"]
        row = dict(state=obs, candidates=candidates, decision_id=i, pending=sorted(pending),
                   processing_fault=info["rules"]["PM"]["processing_fault"],
                   expert_actions={}, action_masks={})
        # 先核对当前候选、动作前缀、条件掩码、发令和实际步长，再交付发令前的状态。
        obs, info = recovery._advance(adapter, obs, info, step, i + 1 == len(steps))
        offset = 0
        for actor in ACTUATOR_IDS:
            choices = candidates[actor]
            if not choices:
                row["action_masks"][actor] = []
                continue
            head = step["heads"][actor]
            j = head["candidate_id"]
            choice = choices[j]
            row["action_masks"][actor] = head["mask"]
            row["expert_actions"][actor] = dict(candidate_id=j, row=offset + j,
                                                 command=choice["command"])
            offset += len(choices)
            if choice["action_type"] == "ROTATE":
                pending.add(actor)
            elif choice["action_type"] != "WAIT":
                pending.discard(actor)
        if i + 1 == len(steps) and adapter.env.get_metrics() != metrics:
            raise ValueError("示范重放的最终指标不符")
        yield row


def _rows(package, *, source_id=None, repo=".", dataset=None):
    if source_id is not None:
        _train_id(source_id)
    catalog = None
    if dataset is not None and not Path(package).is_dir():
        from scenarios.amec import AMECDataset
        catalog = AMECDataset(dataset)
    found = False
    for ep, record in _episodes(Path(package), source_id, Path(repo), catalog):
        found = True
        yield from _episode_rows(ep, record, Path(package).is_dir())
    if not found:
        raise ValueError("未找到相应的训练示范")


def iter_amec_examples(package, *, source_id=None, repo=".", dataset=None):
    """按 AMEC.data.demonstrations.collect 的约定逐步产出 (Frame, labels, masks)。

    package 可指向普通版 demos.jsonl.gz 或故障恢复目录。普通版用 dataset 指定
    AMEC JSON 包目录，省略时从 repo 下读取原始输入。恢复包内嵌输入和配置。
    省略 source_id 时遍历全包，每个来源只读一遍。完整消费后核实最终指标。
    """
    try:
        from AMEC.environment.trajectory import example
        from AMEC.data.features import scale_slots
    except ModuleNotFoundError as exc:
        raise ImportError("请在已配置 DES、AMEC 和 PyTorch 的算法环境中读取训练样本") from exc
    for row in _rows(package, source_id=source_id, repo=repo, dataset=dataset):
        x, y, masks = example(row)
        yield scale_slots(x), y, masks


def _jobs(catalog, out, normal, recovery_dir, limit):
    for pm, package in ((False, Path(normal)), (True, Path(recovery_dir))):
        if not (package.is_dir() if pm else package.is_file()):
            raise ValueError(f"找不到所需的示范包 {package}")
        count = 0
        for ep, record in islice(_episodes(package, None, None, catalog), limit):
            source = _train_id(ep["source_id"])
            case = record["case_id"]
            if case not in (source + "_control", source + "_vary"):
                raise ValueError("示范记录与训练来源不符")
            key = case + ("_pm" if pm else "")
            raw = record["scenario_json"].encode()
            cfg = record["config_json"].encode()
            scenario = starts._json(raw)
            n = len(scenario["batch"])
            directory, name = profile(n)
            path, config = f"scenarios/{directory}/{key}.json", f"configs/{name}"
            if catalog.config(key).name != name:
                raise ValueError(f"{key} 的设备配置与片数不符")
            # 普通版已在 _normal_input 中读取并核验。恢复记录须与配套包逐字节一致。
            if pm and (raw != catalog.path(key).read_bytes() or cfg != catalog.config(key).read_bytes()):
                raise ValueError(f"{key} 与 AMEC 包配对输入不符")
            with (out / path).open("xb") as f:
                f.write(raw)
            target = out / config
            if not target.exists():
                with target.open("xb") as f:
                    f.write(cfg)
            elif target.read_bytes() != cfg:
                raise ValueError(f"{key} 的同容量设备配置不一致")
            item = dict(trajectory_id=key, source_id=source, split="train", seed=record["seed"],
                        scenario=path, config=config, sha256=starts._digest(raw),
                        config_sha256=starts._digest(cfg), n=n, k=len(scenario["recipes"]),
                        trajectory=f"trajectories/{key}.jsonl.gz")
            count += 1
            yield out, item, ep, record, pm
        if not count:
            raise ValueError(f"示范包为空 {package}")


def _export_one(job):
    out, item, ep, record, pm = job
    path = out / item["trajectory"]
    with path.open("xb") as f, gzip.GzipFile(
            filename="", fileobj=f, mode="wb", compresslevel=3, mtime=0) as stream:
        for row in _episode_rows(ep, record, pm):
            row.update(trajectory_id=item["trajectory_id"], next_decision_at=None)
            stream.write(starts._encode(row) + b"\n")
    return dict(item, steps=len(ep["steps"]), trajectory_sha256=starts._digest(path.read_bytes()))


def build_amec_il(dataset, out, *, normal=starts.DEMOS, recovery_dir=recovery.DEFAULT_ROOT,
                  limit=None, workers=1):
    """生成 AMEC 行为克隆专用训练包。limit 分别作用于普通和恢复来源。"""
    from scenarios.amec import AMECDataset
    if (type(workers) is not int or workers < 1
            or limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("来源上限和并行数须为正整数")
    catalog = AMECDataset(dataset)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("configs", "trajectories"):
        (out / folder).mkdir()
    for size in (25, 50):
        (out / "scenarios" / profile(size)[0]).mkdir(parents=True)
    jobs = _jobs(catalog, out, normal, recovery_dir, limit)
    if workers == 1:
        items = list(map(_export_one, jobs))
    else:
        # 限制在途任务，避免主进程同时持有全部解压后的示范。
        items = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while group := list(islice(jobs, 2 * workers)):
                items.extend(pool.map(_export_one, group))
                print(f"{len(items)} trajectories verified", flush=True)
    # AMEC 的 load() 仅在所有轨迹完成并核验后才能读到清单。
    with (out / "train_manifest.json").open("xb") as f:
        f.write(starts._encode(items) + b"\n")
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="含普通和故障场景的 AMEC JSON 包")
    parser.add_argument("--out", type=Path, required=True, help="全新的 BC 训练包目录")
    parser.add_argument("--normal", type=Path, default=starts.DEMOS)
    parser.add_argument("--recovery", type=Path, default=recovery.DEFAULT_ROOT)
    parser.add_argument("--limit", type=int, help="每类最多使用的训练来源数")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    items = build_amec_il(args.dataset, args.out, normal=args.normal, recovery_dir=args.recovery,
                          limit=args.limit, workers=args.workers)
    print(len(items), "trajectories,", sum(item["steps"] for item in items), "decisions")


if __name__ == "__main__":
    main()
