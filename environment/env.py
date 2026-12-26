"""任务一统一在线调度入口。设备状态与仿真时间完全由 simulator 管理。"""
from copy import deepcopy
from math import isfinite

from simulator import ClusterToolSimulator
from simulator.actions import ACTUATOR_IDS
from simulator.config import DEFAULT_CONFIG
from simulator.deadlock import describe_progress
from simulator.events import EventKind
from .action import action_duration_s, validate_actions
from .metrics import get_metrics
from .observation import observe


class ClusterToolEnv:
    """策略提交联合动作，可自主指定下一次决策时刻，所有时刻均为秒。"""

    def __init__(self, *, recipes=None, batch=None, faults=(), config=DEFAULT_CONFIG,
                 check_invariants=False, on_event=None):
        self.config = deepcopy(config) if isinstance(config, dict) else config
        self.check_invariants = check_invariants
        self._on_event = on_event
        self.recipes, self.batch = deepcopy((recipes, batch))
        self._fault_intervals = tuple(faults)
        self.reset()

    def reset(self, *, seed=0):
        """重建独立的时钟、设备和日志，不复用前一批次的事件。"""
        self.seed = seed
        self.simulator = ClusterToolSimulator(
            self.config, self.recipes, self.batch, faults=self._fault_intervals,
            auto_cycle=True, check_invariants=self.check_invariants,
            on_event=self._on_event,
        )
        return self.observe(), self._info()

    def observe(self):
        return observe(self.simulator)

    def get_actions(self):
        """策略侧延续原有动作字符串和目标组成的二元组。"""
        return {actuator_id: [(action.value, target) for action, target in
                              self.simulator.get_available_actions(actuator_id)]
                for actuator_id in ACTUATOR_IDS}

    def get_action_requirements(self) -> dict[str, list[dict]]:
        """与 get_actions() 同序返回各候选的独占端口及机械工时，不实际预约。"""
        simulator = self.simulator
        return {
            actor: [
                dict(reserved_port=simulator.transfers.required_port(actor, action, target),
                     duration_s=action_duration_s(simulator, actor, action))
                for action, target in simulator.get_available_actions(actor)
            ]
            for actor in ACTUATOR_IDS
        }

    def validate_joint_action(self, actions) -> None:
        """只读检查候选和联合预约，非法时抛出 ValueError。等待时机由 step 单独判断。"""
        validate_actions(actions, self.get_actions(), self.simulator.transfers.required_port)

    def get_rules(self):
        """返回当前实例的配方行顺序、设备规则与工时副本。"""
        return self.simulator.get_rules()

    def get_progress(self):
        """诊断当前进展来源。既不推进时间，也不屏蔽物理合法的动作。"""
        return describe_progress(self.simulator, self.get_actions())

    def get_wafer_history(self):
        """按输入顺序返回全批次记录，含已出系统的晶圆。"""
        return self.simulator.get_wafer_history()

    def _info(self):
        candidates = self.get_actions()
        return dict(time=self.simulator.now, candidates=candidates, seed=self.seed,
                    progress=describe_progress(self.simulator, candidates),
                    rules=self.get_rules())

    def get_log_size(self) -> int:
        """当前批次已发生的事件条数，可作为下一次增量读取的起点。"""
        return len(self.simulator.recorder.entries)

    def get_logs(self, start: int = 0) -> list[dict]:
        """返回从 start 起的事件副本，默认从本批次第一条开始。"""
        return self.simulator.recorder.snapshot(start)

    def set_fault(self, pm, failed=True):
        """手动触发或解除 PM 故障。"""
        self.simulator.set_device_fault(pm, failed)

    def step(self, actions, *, next_decision_at=None):
        """一次提交当前联合动作，前进至下一有效事件或指定绝对时刻。"""
        simulator = self.simulator
        if simulator.is_finished():
            raise RuntimeError("批次已完成，请 reset")
        start_at_s = simulator.now
        if next_decision_at is not None and not (
            type(next_decision_at) in (int, float)
            and isfinite(next_decision_at) and next_decision_at > start_at_s
        ):
            raise ValueError("下一决策时刻必须有限且晚于当前时间")

        available = self.get_actions()
        commands = validate_actions(actions, available, simulator.transfers.required_port)
        for actuator_id, action, target in commands:
            simulator.execute_action(actuator_id, action, target)

        if next_decision_at is not None:
            reason = simulator.advance_to(next_decision_at, interruptible=True)
        elif simulator.has_pending_work():
            reason = simulator.advance_to_next_event(interruptible=True)
        elif describe_progress(simulator, available)["status"] == "blocked":
            reason = "blocked"
        else:
            raise ValueError("当前可以执行动作，但没有后续事件可供等待")
        simulator.recorder.record(simulator.now, EventKind.BOUNDARY, reason=reason,
                                  returned=simulator.foup.finished_count)
        info = dict(self._info(), dt=simulator.now - start_at_s, reason=reason)
        return self.observe(), 0.0, simulator.is_finished(), reason == "blocked", info

    def get_metrics(self):
        """正常回盒数用于 WPH。驻留统计包括已判损仍在腔内的晶圆。"""
        return get_metrics(self.simulator)
