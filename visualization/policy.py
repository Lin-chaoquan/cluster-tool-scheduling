"""可视化演示用的在线规则。只看当前 RL 观测和条件掩码。"""

from rl_adapter.schema import LL_IDS, PM_IDS, TBS_IDS


def _available_pms(obs, recipe, second, extra=None):
    """按兼容性和健康位筛选。重投时其他健康腔优先于原腔。"""
    compatible = obs["P"][recipe][13:18] if second else obs["P"][recipe][4:8]
    ids = PM_IDS[4:] if second else PM_IDS[:4]
    options = [pm for pm, ok in zip(ids, compatible) if ok and obs["resources"][pm][6]]
    if extra and extra["is_reentry"] and len(options) > 1:
        old = PM_IDS[extra["interrupted_pm"]]
        return [pm for pm in options if pm != old]
    return options


def _efem(obs, legal):
    # 单片切压，退片和重投优先。限制在制数，给缓冲和退片留出空间。
    for kind in ("EXIT", "RELOAD", "LOAD"):
        for row in legal:
            if row["action_type"] != kind:
                continue
            recipe = row["recipe_row"]
            if kind != "EXIT":
                second = _available_pms(obs, recipe, True)
                if len(obs["W"]) >= len(second):
                    continue
                if kind == "LOAD" and not _available_pms(obs, recipe, False):
                    continue
            return next((r for r in legal if r["action_type"] == kind
                         and r["command"][1] == row["command"][1]
                         and r["transfer_mode"] == "LAST"), row)


def _deliver(obs, legal):
    """持片候选已经过工艺过滤。退片有 PLACE_LAST 时优先提前回气。"""
    resources = obs["resources"]
    for row in reversed(legal):
        if row["action_type"] == "PLACE":
            return row
    chambers = []
    for row in legal:
        if row["action_type"] != "ROTATE":
            continue
        target = row["destination"]
        state = resources[target]
        if target in LL_IDS or target in TBS_IDS and not state[1]:
            return row
        if target in PM_IDS and state[0] and state[6]:
            chambers.append(row)
    if chambers:
        # 依据已回盒数轮换空闲兼容腔，避免长期只选编号较小的 PM。
        completed = sum(inventory[2] for inventory in obs["F"])
        return chambers[completed % len(chambers)]


def _collect(obs, actor, legal):
    resources = obs["resources"]
    # 即使缓冲已满也优先解除 PM 驻留，另一台手可清空缓冲。
    # 从 LL、缓冲取片则要确保本侧有空闲兼容腔。
    wafers = {obs["resource_ids"][w[3:21].index(1)]: i for i, w in enumerate(obs["W"])}
    sources = {r["command"][1]: r for r in legal if r["action_type"] in ("PICK", "ROTATE")}
    chambers = PM_IDS[:4] if actor == "TMA" else PM_IDS[4:]
    pending = []
    for pm in chambers:
        if pm not in wafers:
            continue
        index = wafers[pm]
        wafer = obs["W"][index]
        seconds = resources[pm][7] * obs["time_scale_s"]
        # 已完工按等待时长排序。默认取转放后重新对准约需 30 秒。
        priority = -wafer[21] * obs["time_scale_s"] if wafer[23] else seconds
        pending.append((priority - 30, 0, pm))
    for port in TBS_IDS + LL_IDS:
        if port not in wafers:
            continue
        index = wafers[port]
        if port in LL_IDS:
            if actor != "TMA" or not resources[port][7]:
                continue
            delay = resources[port][2] * obs["time_scale_s"]
            index = obs["ll_slots"][port]["fifo"][0]
            if obs["W"][index][1]:  # 第二道中断重投，经进片槽直达 TMB
                if any(not resources[s][1] for s in TBS_IDS if s.endswith(".IN")):
                    pending.append((delay, 2, port))
                continue
        else:
            delay = resources[port][0] * obs["time_scale_s"]
            if port.endswith(".OUT"):
                if actor == "TMA":
                    pending.append((delay, 1, port))
                continue
            if actor != "TMB":
                continue
        options = _available_pms(obs, obs["recipe_row"][index], actor == "TMB", obs["W_extra"][index])
        if any(resources[pm][0] for pm in options):
            pending.append((delay, 2, port))
    return sources.get(min(pending)[2]) if pending else None


def choose(obs, actor, rows, mask, prefix) -> int:
    """按公开回调协议返回当前头的合法编号，不在会话间保留状态。"""
    legal = [row for row, ok in zip(rows, mask, strict=True) if ok]
    if actor == "EFEM":
        action = _efem(obs, legal)
    elif obs["resources"][actor][4]:
        action = _deliver(obs, legal)
    else:
        action = _collect(obs, actor, legal)
    if action is None:
        action = next((row for row in legal if row["action_type"] == "WAIT"), legal[0])
    return action["candidate_id"]
