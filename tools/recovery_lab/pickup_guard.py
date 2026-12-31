"""V2 标准机械时序的同臂取片风险。只读取当下的公开观测和条件掩码。"""

from rl_adapter.schema import PM_IDS
from visualization.baselines import _time
from visualization.policy import _available_pms, choose as reference

# 取出 5、旋转 10、放片 5、再次对准 10。完成取片才解除驻留。
PICK_S = 5
ROTATE_S = 10
PLACE_S = 5
CYCLE_S = PICK_S + ROTATE_S + PLACE_S + ROTATE_S
RESIDENCE_S = 30
MARGIN_S = 5
EPS = 1e-7


def _ports(actor):
    return PM_IDS[:4] if actor == "TMA" else PM_IDS[4:]


def _due(obs, actor):
    """相对本帧的完工秒数。已完工片为非正数，强退片不受完工驻留约束。"""
    due = {}
    for pm in _ports(actor):
        state = obs["resources"][pm]
        if state[1]:
            due[pm] = state[7] * obs["time_scale_s"]
        elif state[2]:
            column = 3 + obs["resource_ids"].index(pm)
            wafer = next(w for w in obs["W"] if w[column])
            due[pm] = wafer[22] * obs["time_scale_s"] - RESIDENCE_S
    return due


def _slack(times, available):
    """按最早完工次序估算取完所有正常片时最紧张的驻留余量。"""
    slack = RESIDENCE_S
    for ready in times:
        pick = max(available, ready)
        slack = min(slack, ready + RESIDENCE_S - pick - PICK_S)
        available = pick + CYCLE_S
    return slack


def _window(due, pm, placed, duration):
    """假设不再插入其他任务，按完工顺序取片。返回最小时间余量和相邻完工间隔。"""
    end = placed + duration
    times = sorted([*due.items(), (pm, end)], key=lambda item: item[1])
    available = placed + (0 if times[0][0] == pm else ROTATE_S)
    slack = _slack((t for _, t in times), available)
    gap = min((abs(t - end) for t in due.values()), default=None)
    return dict(finish_in_s=end, min_gap_s=gap, slack_s=slack, risk=slack < MARGIN_S - EPS)


def forecast(obs, row, *, mode="resume"):
    """每个合法进腔候选对应的目标腔及风险特征，其他动作返回空字典。"""
    if mode not in ("restart", "resume"):
        raise ValueError("需要指定 restart 或 resume")
    actor, kind, i = row["actuator"], row["action_type"], row["wafer_row"]
    if actor not in ("TMA", "TMB") or i is None:
        return {}
    state = obs["resources"]
    extra = obs["W_extra"][i]
    recipe = obs["recipe_row"][i]
    if kind == "PICK":
        # 末道重投从 LL-A 直接送往 IN，不在首道开工。
        if actor == "TMA":
            if row["source"] != "LL-A" or not obs["W"][i][0]:
                return {}
        elif not row["source"].endswith(".IN"):
            return {}
        targets = _available_pms(obs, recipe, actor == "TMB", extra)
        placed = PICK_S + ROTATE_S + PLACE_S
    elif kind in ("ROTATE", "PLACE") and row["destination"] in _ports(actor):
        targets = [row["destination"]]
        placed = PLACE_S + (ROTATE_S if kind == "ROTATE" else 0)
    else:
        return {}
    due = _due(obs, actor)
    result = {}
    for pm in targets:
        if not state[pm][0] or not state[pm][6]:
            continue
        duration = (
            extra["remaining_processing_s"]
            if mode == "resume" and extra["is_reentry"]
            else _time(obs, recipe, pm) * obs["time_scale_s"]
        )
        result[pm] = _window(due, pm, placed, duration)
    return result


def protect(obs, actor, rows, mask, selected, *, mode="resume"):
    """保留原规则的放行与排队。返回候选编号及便于离线统计的干预类型。"""
    if actor == "EFEM":
        return selected, None
    row = rows[selected]
    kind = row["action_type"]
    legal = [r for r, ok in zip(rows, mask, strict=True) if ok]
    wait = next((r for r in legal if r["action_type"] == "WAIT"), None)
    state = obs["resources"]
    port = row["command"][1]
    if not state[actor][4] and port in _ports(actor) and state[port][4]:
        # 强退片不受正常完工驻留时限约束。检查先取强退片是否挤占
        # 后续一串正常片的窗口，不能只检查最近一片的倒计时。
        due = _due(obs, actor)
        available = CYCLE_S + (ROTATE_S if kind == "ROTATE" else 0)
        if due and _slack(sorted(due.values()), available) < MARGIN_S - EPS:
            target = min(due, key=due.get)
            move = next((r for r in legal if r["command"][1] == target), wait)
            if move and move["candidate_id"] != selected:
                return move["candidate_id"], "priority"
    if kind not in ("PICK", "ROTATE", "PLACE"):
        return selected, None
    options = forecast(obs, row, mode=mode)
    if not options or not all(v["risk"] for v in options.values()):
        return selected, None
    if kind == "PICK" and wait is not None:
        return wait["candidate_id"], "defer"
    if kind in ("ROTATE", "PLACE"):
        # 改去有余量的空闲兼容腔。无替代时不让持片机械臂等待。
        for alternative in legal:
            if alternative["candidate_id"] == selected:
                continue
            other = forecast(obs, alternative, mode=mode)
            if any(not v["risk"] for v in other.values()):
                return alternative["candidate_id"], "reroute"
    return selected, None


def choose(obs, actor, rows, mask, prefix):
    """V2 Resume 基准入口。"""
    original = reference(obs, actor, rows, mask, prefix)
    return protect(obs, actor, rows, mask, original)[0]


def choose_restart(obs, actor, rows, mask, prefix):
    """V2 Restart 入口。重投使用目标腔的完整工时。"""
    original = reference(obs, actor, rows, mask, prefix)
    return protect(obs, actor, rows, mask, original, mode="restart")[0]
