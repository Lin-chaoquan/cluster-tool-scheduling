"""任务一 DES 批次入口。无策略时只输出初始决策帧。"""
import argparse
from importlib import import_module
import json
import sys

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from simulator.actions import ACTUATOR_IDS
from simulator.config import DEFAULT_CONFIG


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
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="仿真配置或设备 JSON")
    parser.add_argument("--scenario", help="任务一场景 JSON，包含配方、批次和可选故障")
    parser.add_argument("--policy", help="可信 Python 模块:选择函数")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10000)
    args = parser.parse_args(argv)
    adapter = RLAdapter(make_env(args.scenario, config=args.config))
    if args.policy:
        module, _, name = args.policy.partition(":")
        if not module or not name:
            parser.error("--policy 格式为 模块:函数")
        choose = getattr(import_module(module), name)
        result = run_episode(adapter, choose, seed=args.seed, max_steps=args.max_steps)
    else:
        obs, info = adapter.reset(seed=args.seed)
        result = dict(status="ready", obs=obs, info=info)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("ready", "finished") else 1


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
