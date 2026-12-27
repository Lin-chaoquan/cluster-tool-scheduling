"""任务一 DES 批次入口。无策略时只输出初始决策帧。"""
import argparse
from importlib import import_module
import json
import sys

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from scenarios.amec import SPLITS
from scenarios.selection import select_sample
from simulator.actions import ACTUATOR_IDS
from simulator.devices import EFEM
from simulator.timing import add_seconds


def select_actions(adapter, obs, info, choose, *, next_decision_at=None):
    """按执行器顺序调用策略，返回通过联合预检的编号字典。"""
    selected = {}
    for actor in ACTUATOR_IDS:
        rows = info["candidates"][actor]
        if not rows:
            continue
        mask = adapter.get_conditional_mask(actor, selected, next_decision_at=next_decision_at)
        index = choose(obs, actor, rows, mask.copy(), selected.copy())
        if type(index) is not int or not 0 <= index < len(mask) or not mask[index]:
            raise ValueError(f"{actor} 返回非法候选编号 {index!r}，时刻 {info['time']} s")
        selected[actor] = index
    adapter.validate_joint_action(selected, next_decision_at=next_decision_at)
    return selected


def _deadline(adapter, info, target, between_events):
    """截止时间不能越过可见事件或新发动作的首次交接。故障只在发生时返回。"""
    if target is None:
        return None
    visible = adapter.env.simulator.get_next_event_time_s()
    if visible is not None and visible <= target:
        return None
    if between_events:
        return target
    for rows in info["candidates"].values():
        for row in rows:
            if row["action_type"] == "WAIT":
                continue
            duration = (EFEM.transport_duration_s if row["action_type"] in ("LOAD", "RELOAD")
                        else row["duration_s"])
            target = min(target, add_seconds(info["time"], duration))
    return target


def advance_fragment(adapter, obs, info, choose, *, target, between_events=False):
    """工作台和训练预运行共用的单步。target 为绝对秒，允许在动作中途停下。

    用 auto_wait=False 防止跨过目标。若上次停在事件之间，只推进原指令，
    直到有业务事件或到达目标。临时截止点不改变策略本来的全等待条件。
    """
    if adapter.auto_wait:
        raise ValueError("限时推进需要 auto_wait=False")
    until = _deadline(adapter, info, target, between_events)

    def online(o, actor, rows, mask, prefix):
        if until is not None and info["progress"]["status"] != "pending_event":
            mask = adapter.get_conditional_mask(actor, prefix)
        index = choose(o, actor, rows, mask.copy(), prefix)
        if type(index) is not int or not 0 <= index < len(mask) or not mask[index]:
            raise ValueError(f"{actor} 返回非法候选编号 {index!r}，时刻 {info['time']} s")
        return index

    selected = {} if between_events else select_actions(
        adapter, obs, info, online, next_decision_at=until)
    cursor = adapter.env.get_log_size()
    obs, _, _, _, info = adapter.step(selected, next_decision_at=until)
    between = until is not None and not any(
        "actuator_id" not in e and e["event"] != "boundary"
        for e in adapter.env.get_logs(cursor)
    )
    return obs, info, between


def run_episode(adapter, choose, *, seed=0, max_steps=10000, next_time=None):
    """从 reset 运行一批。步数上限用于识别持续空转，单独报告。"""
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps 须为正整数")
    obs, info = adapter.reset(seed=seed)
    for step in range(1, max_steps + 1):
        blocked_now = info["progress"]["status"] == "blocked"
        until = None if blocked_now or next_time is None else next_time(obs, info)
        selected = {} if blocked_now else select_actions(
            adapter, obs, info, choose, next_decision_at=until)
        obs, _, done, blocked, info = adapter.step(selected, next_decision_at=until)
        if done or blocked:
            break
    status = "finished" if done else "blocked" if blocked else "step_limit"
    return dict(status=status, steps=step, time=info["time"], progress=info["progress"],
                metrics=adapter.env.get_metrics())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="仿真配置或设备 JSON，省略时支持 V2 包配套配置")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--scenario", help="任务一场景 JSON，包含配方、批次和可选故障")
    inputs.add_argument("--dataset", help="AMEC 独立场景包或含 manifest.csv 的增量包目录")
    parser.add_argument("--wafer-count", type=int, help="1 至 50 片。自定义批次，或按原始片数筛选和校验")
    parser.add_argument("--split", choices=SPLITS, help="数据集划分，默认 train")
    parser.add_argument("--pm-faults", action="store_true", help="选择 AMEC 配对故障版，CSV 模式请指定 PM 包目录")
    parser.add_argument("--policy", help="可信 Python 模块:选择函数")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.dataset is None and (args.split or args.pm_faults):
        parser.error("--split 和 --pm-faults 需配合 --dataset")
    if args.dataset is not None and args.config is not None:
        parser.error("--dataset 使用清单配套设备，不能覆盖 --config")
    case, config = args.scenario, args.config
    try:
        if args.dataset is not None:
            key, case, config = select_sample(args.dataset, split=args.split or "train",
                                              wafer_count=args.wafer_count, pm_faults=args.pm_faults,
                                              seed=args.seed)
        adapter = RLAdapter(make_env(case, config=config, wafer_count=args.wafer_count))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.policy:
        module, _, name = args.policy.partition(":")
        if not module or not name:
            parser.error("--policy 格式为 模块:函数")
        choose = getattr(import_module(module), name)
        result = run_episode(adapter, choose, seed=args.seed, max_steps=args.max_steps)
    else:
        obs, info = adapter.reset(seed=args.seed)
        result = dict(status="ready", obs=obs, info=info)
    if args.dataset is not None:
        result["sample"] = dict(id=key, split=args.split or "train", wafer_count=len(case["batch"]),
                                seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("ready", "finished") else 1


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
