"""在 AMEC 根目录用真实的 AMEC 入口检查 V2。只在内存更新随机模型。"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def _probe_ids(ds):
    """完整包和指定片数子集都在各自的 train 中选择一对，另抽可用的长批。"""
    first = ds.ids("train", pm_faults=False)[0]
    keys = [first, first + "_pm"]
    long_batch = ds.ids("train", pm_faults=True, wafer_count=50)
    if long_batch:
        extra = next((k for k in long_batch if k != keys[1]), None)
        if extra:
            keys.append(extra)
    return keys


def check_ppo(root, torch):
    from AMEC.model.port_policy import PortPolicy
    from AMEC.model.recovery import Recovered, Repair
    from AMEC.model.residual import Residual
    from AMEC.training.ppo import update
    from AMEC.training.ppo_rollout import Rollouts, scenarios
    from scenarios.amec import AMECDataset, SPLITS

    ds = AMECDataset(root)
    sizes = {}
    for split in SPLITS:
        paths = scenarios(root, split)
        if tuple(path.stem for path in paths) != ds.ids(split):
            raise ValueError(f"{split} 两端读取的编号或顺序不一致")
        sizes[split] = len(paths)
    net = Recovered(Residual(PortPolicy()), Repair(True)).eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-5)
    results = []
    for key in _probe_ids(ds):
        path = ds.path(key)
        stream = Rollouts([path], seed=42)
        records, segments = stream.batch(net, 16)
        if segments[0]["wafers"] != ds.make_env(key).get_metrics()["total"]:
            raise ValueError(f"{key} 库存不一致")
        restored = Rollouts([path], seed=42, state=stream.state_dict())
        if restored.live is None or restored.live.o != stream.live.o:
            raise ValueError(f"{key} PPO 断点重放失败")
        stats = update(net, optimizer, records, epochs=1, batch=16)
        if not stats.get("optimizer_steps"):
            raise RuntimeError(f"{key} 未执行梯度更新")
        results.append(dict(id=key, wafers=segments[0]["wafers"], steps=len(records),
                            updates=stats["optimizer_steps"]))
    return dict(splits=sizes, ppo=results)


def check_il(root, torch):
    from AMEC.data.batch import actor, subset, supervise
    from AMEC.model.port_policy import PortPolicy
    from AMEC.training.behavior_cloning import load

    # 仅选取普通/故障、短/长的四条完整训练轨迹，避免把全部帧一次性补齐到内存。
    rows = json.loads((root / "train_manifest.json").read_text(encoding="utf-8"))
    sample = {}
    for row in rows:
        if row["split"] != "train" or not row["trajectory_id"].startswith("train_"):
            raise ValueError("示范清单混入留出场景")
        group = row["n"] > 25, row["trajectory_id"].endswith("_pm")
        if group not in sample:
            item = dict(row)
            for field in ("scenario", "trajectory"):
                path = (root / row[field]).resolve(strict=True)
                if not path.is_relative_to(root.resolve()):
                    raise ValueError("文件超出示范目录")
                item[field] = str(path)
            sample[group] = item
    with TemporaryDirectory() as tmp:
        data = Path(tmp)
        (data / "train_manifest.json").write_text(json.dumps(list(sample.values())), encoding="utf-8")
        batch, items = load("train", "cpu", data)
    count = len(batch["labels"])
    if count != sum(item["steps"] for item in items):
        raise ValueError("AMEC 与示范清单的决策数不一致")
    net = PortPolicy()
    ids = batch["valid"].any(dim=1).nonzero().flatten()[:32]
    if not len(ids):
        raise ValueError("缺少需要决策的动作头")
    part = subset(batch, ids)
    loss = supervise(actor(net, part), part)[0]
    loss.backward()
    if not torch.isfinite(loss) or not any(p.grad is not None for p in net.parameters()):
        raise RuntimeError("监督学习反向传播失败")
    return dict(trajectories=len(rows), checked=len(items), frames=count, loss=float(loss.detach()))


def check_starts(root):
    from AMEC.model.port_policy import PortPolicy
    from AMEC.model.recovery import Recovered, Repair
    from AMEC.model.residual import Residual
    from rl_adapter.training import TrainingEnv
    from scenarios.amec_episode import training_episode
    from scenarios.start_index import start_index

    result = {}
    net = Recovered(Residual(PortPolicy()), Repair(True)).eval()
    for kind, sid, at in (("normal", "train_3642_05", 1179), ("recovery", "train_0000_r04", 789)):
        t = TrainingEnv(starts=root / kind)
        frame = t.reset(mode="random", start_id=sid)
        ep = training_episode(t, *frame)
        if ep.info["time"] != at or ep.a is not t.adapter:
            raise RuntimeError(f"{sid} 接管时重置了现场")
        records, metrics = ep.collect(net, 8)
        if not records or metrics["delta_processing_interruptions"] != (
                metrics["processing_interruptions"] - t.initial_metrics["processing_interruptions"]):
            raise RuntimeError(f"{sid} 未采样或历史中断计数不匹配")
        result[kind] = dict(starts=len(start_index(root / kind)), time=at, steps=len(records))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("exp/datasets/task1_v2"))
    parser.add_argument("--il-dir", type=Path, help="另外验证独立的行为克隆包")
    parser.add_argument("--starts-dir", type=Path, help="另外验证普通和恢复起点")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from AMEC.common.paths import DES, use_des
    if DES.resolve() != Path(__file__).resolve().parents[1]:
        raise RuntimeError("请从 AMEC 根目录调用其 DES 子模块内的检查脚本")
    use_des()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    result = check_ppo(args.data_dir, torch)
    if args.il_dir:
        result["il"] = check_il(args.il_dir, torch)
    if args.starts_dir:
        result["starts"] = check_starts(args.starts_dir)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
