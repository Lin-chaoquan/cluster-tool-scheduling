"""单个工作台的会话。通过统一环境决策，用已发生的日志生成视图。"""
from copy import deepcopy
from math import isfinite

from environment.event_text import event_detail
from evaluation.scenario import make_env, resolve_scenario
from rl_adapter import RLAdapter
from rl_adapter.schema import PM_IDS
from run_simulation import advance_fragment
from simulator.config import load_config
from simulator.events import EventKind
from simulator.timing import add_seconds

from .limits import estimate_limits
from .policy import choose
from .timeline import build_timeline


def _seconds(value):
    if type(value) not in (float, int) or not isfinite(value) or value <= 0:
        raise ValueError("请输入大于零的有限秒数")
    return value


class Session:
    """每个页面独立持有场景副本、适配器、手动故障和日志游标。"""

    def __init__(self, scenario=None, *, config=None, policy=choose, seed=0, wafer_count=None):
        scenario, config = resolve_scenario(scenario, config=config, wafer_count=wafer_count)
        self.config, self.policy, self.seed = config, policy, seed
        self.policy_id = f"{policy.__module__}:{getattr(policy, '__name__', type(policy).__name__)}"
        if scenario is None:
            base = make_env(config=config)
            recipes = dict(zip(base.get_rules()["recipe_ids"], map(list, base.observe()["P"]), strict=True))
            batch = {key: [w["recipe_id"], w["release_at_s"]] for key, w in base.get_wafer_history().items()}
            scenario = dict(version=1, recipes=recipes, batch=batch)
        self.original = deepcopy(scenario)
        self.reset(self.original)

    def reset(self, scenario=None):
        """验证并建立新环境后才替换现场。重置清除手动故障，保留已应用的配方。"""
        case = deepcopy(scenario if scenario is not None else self.case)
        adapter = RLAdapter(make_env(case, config=self.config), auto_wait=False)
        obs, info = adapter.reset(seed=self.seed)
        # 只用生产输入和设备规则。预设故障表不可用于选择是否展示上限。
        devices, _, _ = load_config(self.config)
        limits = estimate_limits(case["recipes"], case["batch"], devices)
        self.case, self.adapter, self.obs, self.info = case, adapter, obs, info
        self.limits = limits
        self.observed_fault = False
        self.manual = set()
        self.intervened = False
        self.steps = self.cursor = 0
        self.logs = []
        self.between_events = False

    def configure(self, pm, times):
        if pm not in PM_IDS or not isinstance(times, dict) or not times:
            raise ValueError("请选择工艺腔和配方")
        case = deepcopy(self.case)
        for recipe, seconds in times.items():
            if recipe not in case["recipes"]:
                raise ValueError("未知配方")
            row = case["recipes"][recipe]
            if row[PM_IDS.index(pm)] == 0:
                raise ValueError("该工艺腔不兼容此配方")
            row[PM_IDS.index(pm)] = _seconds(seconds)
        self.reset(case)

    def fault(self, pm, failed):
        if self.status == "finished":
            raise ValueError("批次已完成，请重置后再操作")
        env = self.adapter.env
        env.set_fault(pm, failed)
        self.intervened = True
        if failed:
            self.manual.add(pm)
        else:
            self.manual.discard(pm)
        self.obs = self.adapter.observe()
        self.info = dict(time=self.obs["time_s"], progress=env.get_progress(),
                         candidates=self.adapter.get_candidates(), action_mask=self.adapter.get_action_mask())
        self.between_events = False

    @property
    def status(self):
        status = self.info["progress"]["status"]
        if status in ("blocked", "finished"):
            return status
        return "step_limit" if self.steps >= 10000 else "ready"

    def _choose(self, obs, actor, rows, mask, prefix):
        try:
            result = self.policy(obs, actor, rows, mask.copy(), prefix)
        except Exception as exc:
            raise ValueError(f"{self.policy_id} 在 {self.info['time']} s 的 {actor} 决策失败，{exc}") from exc
        if type(result) is not int or not 0 <= result < len(mask) or not mask[result]:
            raise ValueError(f"{actor} 策略返回了非法候选编号")
        return result

    def advance(self, seconds=None, *, limit=1):
        """单步、限时播放或分段快进。帧间只有空等待，不重复调用策略。"""
        target = None if seconds is None else add_seconds(self.info["time"], _seconds(seconds))
        for _ in range(limit):
            if self.status != "ready" or target is not None and self.info["time"] >= target:
                break
            was_between = self.between_events
            self.obs, self.info, self.between_events = advance_fragment(
                self.adapter, self.obs, self.info, self._choose, target=target, between_events=was_between)
            if not was_between:
                self.steps += 1
            if self.status == "blocked":
                self.obs, _, _, _, self.info = self.adapter.step({})

    def frame(self, start=0):
        env = self.adapter.env
        raw = env.observe()
        for entry in env.get_logs(self.cursor):
            if entry["event"] == EventKind.FAULT:
                self.observed_fault = True
            if entry["event"] != "boundary":
                self.logs.append(dict(entry, detail=event_detail(entry)))
        self.cursor = env.get_log_size()
        if type(start) is not int or not 0 <= start <= len(self.logs):
            raise ValueError("日志游标无效")
        metrics = env.get_metrics()
        limits = dict(self.limits, observed_fault=self.observed_fault, gap=None)
        if (limits["available"] and not self.observed_fault and metrics["all_successful"]
                and not metrics["residence_violation_count"]):
            limits["gap"] = metrics["makespan_s"] / limits["lower_s"] - 1
        result = dict(time=self.info["time"], status=self.status, steps=self.steps, policy=self.policy_id,
                      progress=self.info["progress"], metrics=metrics, limits=limits,
                      devices=raw["devices"], reserved=raw["reserved"],
                      wafers=env.get_wafer_history(), manual=sorted(self.manual),
                      recipes=self.case["recipes"], rules=env.get_rules()["PM"],
                      modified=self.case != self.original, intervened=self.intervened, logs=self.logs[start:])
        if start < len(self.logs):
            result["timeline"] = build_timeline(self.logs, result["time"])
        return result
