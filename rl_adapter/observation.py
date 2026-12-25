"""由同一决策时刻的公开快照、规则和候选生成网络输入。这里不推进时钟。"""

from .schema import (
    DEFAULT_TIME_SCALE_S, EFEM_STATES, ENDPOINTS, LL_IDS, PM_IDS, PM_STATES,
    RESOURCE_IDS, TBS_IDS, TM_STATES, validate_time_scale,
)


def _one_hot(value, options: tuple) -> list[int]:
    """未知枚举不能悄悄变成表示空端点的全零向量。"""
    row = [0] * len(options)
    row[options.index(value)] = 1
    return row


def _recipe(times: tuple, scale: float) -> list[float]:
    """按工序依次写入各腔工时及兼容位。兼容性只取决于配方。"""
    result = []
    for stage in (times[:4], times[4:]):
        result.extend(t / scale for t in stage)
        result.extend(int(t > 0) for t in stage)
    return result


def _wafer(wafer: dict, times: tuple, now_s: float, scale: float) -> list[float]:
    """就绪等待到开始取片为止，驻留计时到实际离腔为止，超时保留负值。"""
    completed = wafer["completed_stages"]
    ready = wafer["ready_for_pickup_at_s"]
    deadline = wafer["residence_deadline_s"]
    row = [
        *_one_hot(completed, (0, 1, 2)),
        *_one_hot(wafer["location_id"], RESOURCE_IDS),
        0 if ready is None else (now_s - ready) / scale,
        0 if deadline is None else (deadline - now_s) / scale,
        int(deadline is not None),
    ]
    for index, stage in enumerate((times[:4], times[4:])):
        compatible = [t for t in stage if t > 0] if index >= completed else []
        row.extend((min(compatible, default=0) / scale, len(compatible)))
    return row


def _interruption(wafer: dict, scale: float) -> dict:
    """中断进度随晶圆移动，到重投工序再次开工时清除。"""
    pm = wafer["interrupted_pm_id"]
    remaining_s = wafer["remaining_processing_s"]
    return dict(interrupted_stage=wafer["interrupted_stage"],
                interrupted_pm=PM_IDS.index(pm) if pm is not None else None,
                remaining_processing_s=remaining_s,
                remaining_processing=0 if remaining_s is None else remaining_s / scale)


def _actuator(name: str, device: dict, scale: float) -> list[float]:
    """EFEM 两段进片合并编码。初始未知位置、隔离区和无目标均用全零端点。"""
    state = device["state"]
    if name == "EFEM":
        operation = {"TRANSPORTING": "LOAD", "PLACING": "LOAD", "UNLOADING": "EXIT", "IDLE": "WAIT"}
        row = _one_hot(operation[state], EFEM_STATES)
        held = device["current_wafer_id"]
        current = device["last_reached_port_id"]
    else:
        row = _one_hot(state, TM_STATES)
        held = device["held_wafer_id"]
        current = device["facing_port_id"]
    row.extend((int(held is not None), device["remaining_time_s"] / scale))
    ports = ENDPOINTS[name]
    for port in (current, device["target_port_id"]):
        row.extend([0] * len(ports) if port in (None, "ISOLATED") else _one_hot(port, ports))
    return row


def _resources(raw: dict, scale: float) -> dict:
    """将物理状态按资源角色编码。即将交接和已经交接的补位意图都必须可见。"""
    devices = raw["devices"]
    result = {}
    for name in PM_IDS:
        pm = devices[name]
        result[name] = [*_one_hot(pm["state"], PM_STATES), int(not pm["is_faulted"]),
                        pm["remaining_time_s"] / scale]
    for name in LL_IDS:
        lock = devices[name]
        command = raw["lock_actions"].get(name, "")
        is_load = lock["direction"] == "IN"
        refill = is_load and (command.endswith("_REFILL") or raw["refill_after_pick"])
        result[name] = [
            *raw["resources"][name][:2], lock["remaining_time_s"] / scale, lock["wafer_count"],
            int(name in raw["reserved"]), int(command.endswith("_LAST")), int(refill), int(is_load),
        ]
    for name in TBS_IDS:
        remaining_s, occupied = raw["resources"][name]
        result[name] = [remaining_s / scale, occupied]
    for name in ENDPOINTS:
        result[name] = _actuator(name, devices[name], scale)
    return result


def _lock_slots(raw: dict, wafer_rows: dict) -> dict:
    """槽位编号保持固定，回气补位后 FIFO 队首可能位于第二槽。"""
    result = {}
    for name in LL_IDS:
        lock = raw["devices"][name]
        slots = {key: wafer_rows.get(slot["current_wafer_id"]) for key, slot in lock["slots"].items()}
        result[name] = dict(slots=slots, fifo=tuple(slots[key] for key in lock["occupied_slot_ids"]),
                            reserved_slot_id=raw["reserved_slots"].get(name))
    return result


def encode_observation(raw: dict, rules: dict, actions: dict, *, time_scale_s=DEFAULT_TIME_SCALE_S) -> dict:
    """提取任务一的状态和关联索引。所有行号从零开始，原始编号只用于映射。"""
    validate_time_scale(time_scale_s)
    if raw["resources"].keys() != set(RESOURCE_IDS):
        raise ValueError("当前 RL 编码要求任务一的 18 个标准资源，包括 TBS-A 和 TBS-B 的进退片槽")

    # 未使用的配方不占行。即使某类晶圆全部完成或隔离，其批内行号仍保持不变。
    recipes = dict(zip(rules["recipe_ids"], raw["P"], strict=True))
    recipe_ids = tuple(rules["batch_recipe_ids"])
    recipe_rows = {key: i for i, key in enumerate(recipe_ids)}
    wafers = raw["wafers"]
    wafer_ids = tuple(w["wafer_id"] for w in wafers)
    wafer_rows = {key: i for i, key in enumerate(wafer_ids)}
    total, fraction, now_s = raw["G"]
    heads = {raw["devices"][name]["current_wafer_id"] for name in LL_IDS}
    extras = [
        dict(return_required=w["return_required"], is_damaged=w["damage_reason"] is not None,
             is_queue_head=w["wafer_id"] in heads,
             is_reentry=w["interrupted_stage"] is not None and not w["return_required"],
             **_interruption(w, time_scale_s))
        for w in wafers
    ]

    # 原始 reentry 也包含强退途中及已重投的在制片。只让实际回盒的晶圆进入重投表。
    reentry_ids = tuple(raw["devices"]["FOUP"]["reentry_wafer_ids"])
    reentry = []
    for key in reentry_ids:
        wafer = raw["reentry"][key]
        reentry.append(dict(recipe_row=recipe_rows[wafer["recipe_id"]],
                            can_reload=("RELOAD", key) in actions["EFEM"],
                            **_interruption(wafer, time_scale_s)))
    return dict(
        W=[_wafer(w, recipes[w["recipe_id"]], now_s, time_scale_s) for w in wafers],
        W_extra=extras, recipe_row=[recipe_rows[w["recipe_id"]] for w in wafers],
        P=[_recipe(recipes[key], time_scale_s) for key in recipe_ids],
        F=[list(raw["F"][key]) for key in recipe_ids],
        G=[total, fraction, now_s / time_scale_s], resources=_resources(raw, time_scale_s),
        ll_slots=_lock_slots(raw, wafer_rows), reentry=reentry,
        wafer_ids=wafer_ids, recipe_ids=recipe_ids, reentry_ids=reentry_ids, resource_ids=RESOURCE_IDS,
        time_s=now_s, time_scale_s=time_scale_s,
    )
