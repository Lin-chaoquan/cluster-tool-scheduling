"""任务一的强化学习入口。复用同一仿真环境，适配器不持有设备或独立时钟。"""
from environment import ClusterToolEnv

from .action import build_candidates, decode_actions
from .decision import advance
from .masks import action_masks, can_wait, conditional_mask, validate_wait
from .observation import encode_observation
from .schema import DEFAULT_TIME_SCALE_S, validate_time_scale


class RLAdapter:
    """构造时不重置现场。候选编号只在当前决策内有效，每次查询均使用最新现场。"""

    def __init__(self, env: ClusterToolEnv, *, auto_wait: bool = True,
                 time_scale_s: float = DEFAULT_TIME_SCALE_S):
        validate_time_scale(time_scale_s)
        if type(auto_wait) is not bool:
            raise ValueError("auto_wait 必须为布尔值")
        self.env = env
        self.auto_wait = auto_wait
        self.time_scale_s = time_scale_s
        self.observe()  # 接管中途现场时也在发令前检查编码所需的拓扑。

    def _encode(self, raw, actions, rules):
        return encode_observation(raw, rules, actions, time_scale_s=self.time_scale_s)

    def _frame(self, raw, info):
        actions, rules = info["candidates"], info["rules"]
        obs = self._encode(raw, actions, rules)
        candidates = build_candidates(raw, obs, actions, self.env.get_action_requirements(), rules)
        allow_wait = can_wait(info["progress"]["status"], info["time"], None)
        return obs, dict(info, candidates=candidates, action_mask=action_masks(actions, allow_wait))

    def reset(self, *, seed=0):
        """仅在显式 reset 时重建底层环境，返回初始编码和决策信息。"""
        return self._frame(*self.env.reset(seed=seed))

    def observe(self):
        """只读最新编码，包含已发生的手动故障和恢复。"""
        return self._encode(self.env.observe(), self.env.get_actions(), self.env.get_rules())

    def get_candidates(self):
        """按执行器返回候选行及本次决策的资源、晶圆、配方关联。"""
        raw, actions, rules = self.env.observe(), self.env.get_actions(), self.env.get_rules()
        obs = self._encode(raw, actions, rules)
        return build_candidates(raw, obs, actions, self.env.get_action_requirements(), rules)

    def _allow_wait(self, next_decision_at):
        return can_wait(self.env.get_progress()["status"], self.env.get_metrics()["elapsed_s"],
                        next_decision_at)

    def get_action_mask(self, *, next_decision_at=None):
        """返回各头独立掩码，按条件采样时还需查询 get_conditional_mask。"""
        return action_masks(self.env.get_actions(), self._allow_wait(next_decision_at))

    def get_conditional_mask(self, actor, prefix, *, next_decision_at=None):
        """prefix 为所有非忙碌前序头的候选编号，返回当前头的布尔列表。"""
        return conditional_mask(self.env, self.env.get_actions(), actor, prefix,
                                self._allow_wait(next_decision_at))

    def validate_joint_action(self, selected, *, next_decision_at=None) -> None:
        """预检候选编号、端口冲突和全等待，成功返回 None。"""
        if self.env.get_progress()["status"] == "finished":
            raise RuntimeError("批次已完成，请 reset")
        commands = decode_actions(selected, self.env.get_actions())
        self.env.validate_joint_action(commands)
        validate_wait(commands, self._allow_wait(next_decision_at))

    def step(self, selected, *, next_decision_at=None):
        """提交一组候选编号。指定绝对时刻时保留原环境的时间与异常边界。"""
        commands = decode_actions(selected, self.env.get_actions())
        raw, reward, done, truncated, info = advance(
            self.env, commands, next_decision_at=next_decision_at, auto_wait=self.auto_wait,
        )
        obs, info = self._frame(raw, info)
        return obs, reward, done, truncated, info
