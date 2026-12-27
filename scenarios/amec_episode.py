"""把 TrainingEnv 的当前起点交给可选的 AMEC Episode，保留同一个仿真器。"""


def _pending_turns(logs):
    """与 AMEC Episode._remember 一致，WAIT 和转向完成事件都不清除转向标记。"""
    pending = set()
    for entry in logs:
        actor = entry.get("actuator_id")
        if actor not in ("TMA", "TMB"):
            continue
        if entry["event"] == "ROTATE":
            pending.add(actor)
        elif entry["event"] in ("PICK", "PLACE", "PLACE_LAST"):
            pending.discard(actor)
    return pending


def _current_frame(training, obs, info):
    adapter = training.adapter
    if adapter is None:
        raise RuntimeError("请先调用 TrainingEnv.reset 取得起点")
    env = adapter.env
    metrics = env.get_metrics()
    current = adapter.observe()
    frame = dict(time=metrics["elapsed_s"], seed=env.seed, rules=env.get_rules(),
                 progress=env.get_progress(), candidates=adapter.get_candidates(),
                 action_mask=adapter.get_action_mask())
    if (training.start_time_s != frame["time"] or training.initial_metrics != metrics
            or current != obs or frame != info):
        raise ValueError("训练起点已过期或与现场不符，请使用本次 reset 返回的 obs 和 info")
    if frame["progress"]["status"] in ("finished", "blocked"):
        raise ValueError("已结束或受阻的现场不能接管")
    return current, frame, metrics


def training_episode(training, obs, info, *, seed=42):
    """从刚取得的起点启动 AMEC 的单个 Episode，直接用 ep.collect 分段采样。

    seed 只标记 AMEC 采样轮次，DES 沿用起点种子。接管后由 ep 独占推进。
    ep.initial_metrics 保留接管前的累计量。每次 collect 的整批指标延续原有
    语义，delta_faults、delta_processing_interruptions 和 delta_fault_returns
    仅统计本段。AMEC 默认的 30,000 秒截止时间以整批开始为零点。
    """
    current, frame, initial = _current_frame(training, obs, info)
    try:
        from AMEC.environment.episode import Episode, Limits
        from AMEC.data.features import ports
        from AMEC.model.recovery import prepare
    except ModuleNotFoundError as exc:
        raise ImportError("请在已配置 DES、AMEC 和 PyTorch 的算法环境中接管训练起点") from exc

    class TrainingEpisode(Episode):
        def collect(self, net, steps, mode="sample", *, store=True):
            env = self.a.env
            cursor = env.get_log_size()
            before = env.get_metrics()
            records, metrics = super().collect(net, steps, mode, store=store)
            metrics["delta_faults"] = sum(e["event"] == "fault" for e in env.get_logs(cursor))
            for key in ("processing_interruptions", "fault_returns"):
                metrics["delta_" + key] = metrics[key] - before[key]
            return records, metrics

    ep = TrainingEpisode(None, seed, adapter=training.adapter,
                         start=lambda adapter, seed: (current, frame),
                         limits=Limits(max_seconds=30000), transform=ports)
    ep.initial_metrics = initial
    ep.pending.update(_pending_turns(ep.a.env.get_logs()))
    return prepare(ep)
