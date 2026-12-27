"""训练采样器的三种开局。预运行只交接同一现场，不改变 RLAdapter.reset 的原语义。"""
from importlib import import_module
from math import isfinite
from pathlib import Path
from random import Random
import re

from evaluation.scenario import make_env, validate_wafer_count
from run_simulation import advance_fragment, select_actions
from scenarios.amec import AMECDataset
from scenarios.catalog import DEFAULT_ROOT, PM_ROOT, DatasetCatalog
from scenarios.generate_starts import DEFAULT_ROOT as STARTS_ROOT, eligible_start, restore_start
from scenarios.start_index import start_index
from .adapter import RLAdapter


def _callback(policy):
    """仅解析调用方显式提供的可信回调。清单中的策略名不会被加载。"""
    if callable(policy):
        return policy
    if isinstance(policy, str) and policy.count(":") == 1:
        module, name = policy.split(":")
        if module and name:
            callback = getattr(import_module(module), name, None)
            if callable(callback):
                return callback
    raise ValueError("请提供可信的五参数策略函数或 模块:函数")


def _warmup(adapter, obs, info, choose, *, target=None, decisions=None):
    """按事件预运行。指定秒数可截在动作中间，随机步数则等到可接手的决策帧。"""
    keys = tuple(info)
    between = False
    for step in range(10001):
        if info["progress"]["status"] in ("blocked", "finished"):
            raise ValueError(f"到达训练起点前批次已结束或受阻，当前 {info['time']} 秒")
        if (target is not None and info["time"] == target or
                decisions is not None and step >= decisions and eligible_start(obs, info)):
            # 保留原时钟、设备和历史，截去预运行的最后一个奖励区间。
            return RLAdapter(adapter.env), obs, {key: info[key] for key in keys}
        if step == 10000:
            break
        if target is not None:
            obs, info, between = advance_fragment(
                adapter, obs, info, choose, target=target, between_events=between)
        else:
            selected = select_actions(adapter, obs, info, choose)
            obs, _, _, _, info = adapter.step(selected)
    raise ValueError("预运行达到 10,000 步仍未到达训练起点")


class TrainingEnv:
    """每个采样器持有一个独立环境。先 reset，再用 adapter 选择动作、step 推进。

    默认 random 从已核验起点包抽取。starts 也可指向故障恢复起点包。
    指定 dataset 或 pm_faults=True 时从 train 现场预运行随机策略。
    wafer_count 按原批次总片数筛选，接手时已完工或退回的片也计入总数。
    每次成功 reset 后替换 adapter，失败保留旧现场。
    """

    def __init__(self, *, starts=None, dataset=None, pm_faults=False, policies=None, seed=0,
                 wafer_count=None):
        self._wafer_count = None if wafer_count is None else validate_wafer_count(wafer_count)
        self._live = dataset is not None or pm_faults
        if self._live and starts is not None:
            raise ValueError("预生成起点包和在线训练目录只能选择一个")
        self._starts = STARTS_ROOT if starts is None else Path(starts)
        root = (PM_ROOT if pm_faults else DEFAULT_ROOT) if dataset is None else dataset
        if dataset is not None and not isinstance(root, AMECDataset) and AMECDataset.has_manifest(root):
            root = AMECDataset(root)
        if isinstance(root, AMECDataset):
            if pm_faults:
                raise ValueError("JSON 包同时提供两版，指定故障编号时使用 _pm 后缀")
            self._catalog = root
        else:
            self._catalog = DatasetCatalog(root, pm_faults=pm_faults)
        self._policies = (("visualization.policy:choose", "visualization.baselines:spt")
                          if policies is None else tuple(policies))
        if not self._policies or isinstance(policies, str):
            raise ValueError("policies 应为非空策略序列")
        self._rng = Random(seed)
        self._ids = None
        self.adapter = None
        self.start_id = None
        self.start_time_s = None
        self.initial_metrics = None

    def _sample_id(self, rng):
        if self._ids is None:
            n = self._wafer_count
            if self._live:
                ids = self._catalog.train_ids() if n is None else self._catalog.train_ids(wafer_count=n)
            else:
                ids = tuple(k for k, row in start_index(self._starts).items()
                            if n is None or row["total_wafers"] == str(n))
            if not ids and n is not None:
                raise ValueError(f"当前 train 清单中没有 {n} 片的批次")
            if not ids or len(set(ids)) != len(ids):
                raise ValueError("训练清单为空或起点编号重复")
            self._ids = ids
        return rng.choice(self._ids)

    def _fresh(self, scenario, config, seed, *, auto_wait):
        case_id = isinstance(scenario, str) and re.fullmatch(
            r"(train|validation|test|stress)_[0-9]{4}_[a-z]+(?:_pm)?", scenario)
        if self._live or case_id:
            if not case_id or case_id[1] != "train" or config is not None:
                raise ValueError("清单模式使用 train 场景编号和配套配置")
            row = self._catalog.detail(scenario)
            if row["split"] != "train":
                raise ValueError("只能采样 train")
            scenario, config = row["scenario"], row["config"]
        env = make_env(scenario, config=config, check_invariants=True, wafer_count=self._wafer_count)
        adapter = RLAdapter(env, auto_wait=auto_wait)
        obs, info = adapter.reset(seed=seed)
        return adapter, obs, info

    def reset(self, *, mode="empty", scenario=None, config=None, policy=None,
              start_time=None, start_id=None, seed=None):
        """返回当前决策前的 (obs, info)，不返回轨迹、审计字段或未来故障。

        empty 从零秒开始。expert 运行指定策略至绝对 start_time。
        random 有起点包时可用 start_id 复现。seed 控制本次抽样，省略时延续实例序列。
        """
        rng = self._rng if seed is None else Random(seed)
        env_seed = 0 if seed is None else seed
        if mode == "random":
            if any(v is not None for v in (scenario, config, policy, start_time)):
                raise ValueError("random 自动选择场景、策略和时刻")
            if self._live:
                if start_id is not None:
                    raise ValueError("在线抽样用 seed 复现，start_id 仅用于起点包")
                scenario = self._sample_id(rng)
                choose = _callback(rng.choice(self._policies))
                first = self._fresh(scenario, None, env_seed, auto_wait=True)
                result = _warmup(*first, choose, decisions=rng.randint(1, 128))
            else:
                if start_id is None:
                    start_id = self._sample_id(rng)
                if isinstance(start_id, str) and re.fullmatch(r"train_[0-9]{4}_r[0-9]{2}", start_id):
                    from scenarios.generate_recovery import restore_recovery
                    result = restore_recovery(self._starts, start_id)
                else:
                    result = restore_start(self._starts, start_id)
        elif mode in ("empty", "expert"):
            if start_id is not None:
                raise ValueError("只有 random 回放接受 start_id")
            if self._live and scenario is None:
                scenario = self._sample_id(rng)
            if mode == "empty":
                if policy is not None or start_time is not None:
                    raise ValueError("empty 从 0 秒开始，不接受预运行策略或时刻")
                result = self._fresh(scenario, config, env_seed, auto_wait=True)
            else:
                if (type(start_time) not in (float, int) or not isfinite(start_time)
                        or start_time < 0):
                    raise ValueError("expert 需要非负有限秒数 start_time")
                choose = _callback(policy)
                first = self._fresh(scenario, config, env_seed, auto_wait=False)
                result = _warmup(*first, choose, target=start_time)
        else:
            raise ValueError("mode 须为 empty、expert 或 random")
        adapter, obs, info = result
        metrics = adapter.env.get_metrics()
        if self._wafer_count is not None and metrics["total"] != self._wafer_count:
            raise ValueError(f"训练起点原批次为 {metrics['total']} 片，要求 {self._wafer_count} 片")
        self.adapter = adapter
        self.start_id = start_id
        self.start_time_s = info["time"]
        self.initial_metrics = metrics
        return obs, info

    def step(self, selected, *, next_decision_at=None):
        """训练区间从本次接手开始，返回与 RLAdapter.step 相同的五元组。"""
        if self.adapter is None:
            raise RuntimeError("请先 reset 选择训练起点")
        return self.adapter.step(selected, next_decision_at=next_decision_at)
