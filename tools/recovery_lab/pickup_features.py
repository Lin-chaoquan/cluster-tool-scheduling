"""逐候选的取片风险特征。保留 AMEC 动作原序，独立于网络和掩码。"""

from simulator.actions import ACTUATOR_IDS

from .pickup_guard import (
    CYCLE_S,
    EPS,
    MARGIN_S,
    PICK_S,
    PLACE_S,
    RESIDENCE_S,
    ROTATE_S,
    _due,
    _ports,
    _slack,
    forecast,
)

COLUMNS = ("to_pm", "fault_pick", "uses_remaining", "finish", "has_peer", "gap", "slack", "risk")
EMPTY = (0.0,) * len(COLUMNS)


def _features(obs, row, mode):
    actor = row["actuator"]
    if actor == "EFEM":
        return EMPTY
    kind, port = row["command"]
    resources = obs["resources"]
    if (
        kind in ("PICK", "ROTATE")
        and not resources[actor][4]
        and port in _ports(actor)
        and resources[port][4]
    ):
        times = sorted(_due(obs, actor).values())
        available = CYCLE_S + (ROTATE_S if kind == "ROTATE" else 0)
        slack = _slack(times, available)
        return (0, 1, 0, 0, int(bool(times)), 0, slack / RESIDENCE_S, int(slack < MARGIN_S - EPS))
    options = forecast(obs, row, mode=mode)
    if not options:
        return EMPTY
    # PICK 时尚未选择目标，使用可行空腔中余量最大的一个，同分取较早完工。
    best = max(options.values(), key=lambda v: (v["slack_s"], -v["finish_in_s"]))
    gap = best["min_gap_s"]
    scale = obs["time_scale_s"]
    resume = mode == "resume" and obs["W_extra"][row["wafer_row"]]["is_reentry"]
    return (
        1,
        0,
        int(resume),
        best["finish_in_s"] / scale,
        int(gap is not None),
        (gap or 0) / scale,
        best["slack_s"] / RESIDENCE_S,
        int(best["risk"]),
    )


def candidate_features(obs, info):
    """返回 (action_ids, values)。所有行与 AMEC frame.action_ids 对齐，含 WAIT。"""
    rules = info["rules"]
    tm, pm = rules["TM"], rules["PM"]
    mode = pm["processing_fault"]
    if (
        mode not in ("restart", "resume")
        or pm["residence_limit_s"] != RESIDENCE_S
        or (tm["pick_s"], tm["rotate_s"], tm["place_s"], tm["empty_rotation"]["duration_s"])
        != (PICK_S, ROTATE_S, PLACE_S, ROTATE_S)
    ):
        raise ValueError("仅支持 V2 的机械时序、驻留限制和加工故障机制")
    ids, values = [], []
    for actor in ACTUATOR_IDS:
        for j, row in enumerate(info["candidates"][actor]):
            if row["candidate_id"] != j or row["actuator"] != actor:
                raise ValueError("候选行号或执行器不匹配")
            ids.append((actor, j))
            values.append(_features(obs, row, mode))
    return tuple(ids), tuple(values)
