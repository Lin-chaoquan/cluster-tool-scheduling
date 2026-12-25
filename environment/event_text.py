"""把一条已发生的事件转为简述、带关联号的说明或终端行。仅使用公开日志。"""
from unicodedata import east_asian_width

_ACTIONS = {
    "LOAD": "开始进片", "EXIT": "开始退片", "PICK": "开始取片",
    "PLACE": "开始放片", "ROTATE": "开始旋转", "WAIT": "等待",
    "LOAD_LAST": "开始进片（本片后切压）", "LOAD_REFILL": "开始进片（取一片后补位）",
    "RELOAD": "开始重投", "RELOAD_LAST": "开始重投（本片后切压）",
    "RELOAD_REFILL": "开始重投（取一片后补位）",
    "PLACE_LAST": "开始放片（本片后切压）", "EXIT_LAST": "开始退片（本片后切压）",
}
_PHASES = {
    "processing_started": "开始加工", "processing_completed": "加工完成",
    "buffer_started": "开始缓冲", "buffer_ready": "缓冲完成，可取片",
    "cleaning_started": "开始 WLC 清洁", "cleaning_deferred": "WLC 清洁待恢复后启动",
    "cleaning_completed": "WLC 清洁完成",
}
_PM_STATES = {
    "IDLE": "空闲", "PROCESSING": "加工中", "AWAITING_PICKUP": "完工待取",
    "CLEANING": "清洁中", "PROCESSING_PAUSED": "加工暂停",
    "CLEANING_PAUSED": "清洁暂停", "AWAITING_DISPOSAL": "待清退",
    "AWAITING_RETURN": "中断待回盒",
}
_REASONS = {
    "event": "设备或批次事件", "decision": "到达指定时刻", "fault": "设备故障",
    "recovery": "设备恢复", "damage": "晶圆判损", "finished": "批次完工",
    "blocked": "当前受阻",
}


def _action_text(entry: dict) -> str:
    """取放的端点表示交接位置，旋转的端点仅表示朝向。"""
    kind, target = entry["event"], entry.get("target")
    source, destination = entry.get("source_id"), entry.get("destination_id")
    wafer = entry.get("wafer_id")
    text = _ACTIONS[kind]
    if kind == "ROTATE":
        text = "开始持片旋转" if wafer else "开始空手旋转"
    if kind.startswith("LOAD") and target:
        text += f"（配方 {target}）"
    if source and destination:
        text += f"，{source} → {destination}"
    elif target and kind in ("PICK", "PLACE", "ROTATE"):
        text += f"，目标 {target}"
    return text


def _event_text(entry: dict) -> str:
    """终端分列显示片号、动作号和设备，这里只写动作及结果。"""
    kind = entry["event"]
    port = entry.get("port_id")
    if kind in _ACTIONS:
        return _action_text(entry)
    if kind == "initialized":
        return (f"初始化完成，共 {entry['total']} 片，进片口 {entry['load_port_id']}，"
                f"退片口 {entry['unload_port_id']}")
    if kind == "release":
        return "晶圆已释放"
    if kind in ("switch", "pressure_changed"):
        phase = {"PUMPING_DOWN": "抽真空", "VENTING": "恢复大气压"}.get(entry.get("state"), "切压")
        text = f"开始{phase}" if kind == "switch" else f"{phase}完成"
        if entry.get("occupied_slots"):
            return text + "，" + "、".join(f"{key} {value}" for key, value in entry["occupied_slots"].items())
        return text
    if kind == "placement":
        return "运输完成，开始放片" + (f" → {port}" if port else "")
    if kind == "transfer":
        location = entry["location_id"]
        source = f"从 {port} " if port and port != location else ""
        if location == "FOUP":
            return f"{source}退片完成，已回盒（FOUP）"
        if location == "ISOLATED":
            return f"{source}清退完成，已进入隔离区（ISOLATED）"
        return f"进片完成，已放入 {location}"
    if kind == "pick_completed":
        return f"取片完成，从 {port} 取出"
    if kind == "rotation_completed":
        mode = "持片" if entry.get("wafer_id") else "空手"
        return f"{mode}旋转完成，已对准 {port}"
    if kind == "place_completed":
        return f"放片完成，已放入 {port}"
    if kind == "place_rejected":
        return f"{port} 拒绝接片，继续持片"
    if kind in _PHASES:
        text = _PHASES[kind]
        if kind in ("cleaning_started", "cleaning_deferred"):
            text = "晶圆离腔，" + text
        if entry.get("duration_s") is not None:
            text += f"，工时 {entry['duration_s']} s"
        if kind == "processing_completed" and entry.get("residence_deadline_s") is not None:
            text += f"，驻留截止时刻 {entry['residence_deadline_s']} s"
        return text
    if kind in ("fault", "recovery"):
        text = "发生故障" if kind == "fault" else "故障恢复"
        before, after = entry.get("previous_state"), entry.get("current_state")
        if before and after:
            text += f"，{_PM_STATES.get(before, before)}"
            if after != before:
                text += f" → {_PM_STATES.get(after, after)}"
        if kind == "recovery" and entry.get("remaining_s") is not None:
            text += f"，剩余工时 {entry['remaining_s']} s"
        return text
    if kind == "scrapped":
        return "加工故障，晶圆报废"
    if kind in ("return_required", "fault_returned"):
        status = "加工中断，须先回盒" if kind == "return_required" else "故障回盒完成，待重投"
        return f"{status}，第 {entry['stage']} 阶段剩余 {entry['remaining_s']} s"
    if kind == "damaged":
        return f"驻留超时判损，截止时刻 {entry['residence_deadline_s']} s"
    if kind == "batch_completed":
        return f"批次完工，良品回盒 {entry['completed']} 片，隔离 {entry['disposed']} 片"
    if kind == "boundary":
        reason = entry.get("reason")
        text = "交还控制权"
        if reason and reason != "event":
            text += f"（{_REASONS.get(reason, reason)}）"
        if "returned" in entry:
            text += f"，已回盒 {entry['returned']} 片"
        return text
    return f"未识别事件 {kind}"


def _single_line(text: str) -> str:
    return " ".join(text.splitlines())


def event_detail(entry: dict) -> str:
    """用于已单列时间、设备、动作号与交接槽的报告，切压时保留各槽与晶圆的对应关系。"""
    wafer = entry.get("wafer_id")
    label = f"{wafer} " if wafer and not entry.get("occupied_slots") else ""
    return _single_line(label + _event_text(entry))


def _slot(entry: dict) -> str:
    return f"（槽位 {entry['slot_id']}）" if entry.get("slot_id") else ""


def event_description(entry: dict) -> str:
    """独立阅读的事件说明，含片号、交接槽与关联动作号。"""
    number = f"  #{entry['action_id']}" if entry.get("action_id") is not None else ""
    return _single_line(event_detail(entry) + _slot(entry) + number)


def _column(value: str, width: int) -> str:
    """按等宽终端的显示宽度补齐，中英文混排且不截断长编号。"""
    cells = sum(2 if east_asian_width(char) in "FW" else 1 for char in value)
    return value + " " * max(0, width - cells)


def _columns(time: str, device: str, wafers: str, number: str, text: str) -> str:
    return _single_line(f"{_column(time, 11)}  {_column(device, 9)}  {_column(wafers, 8)}  "
                        f"{_column(number, 6)}  {text}")


EVENT_HEADER = _columns("时刻 (s)", "设备", "关联片号", "动作号", "事件")


def format_event(entry: dict) -> str:
    """每条事件一行。保留浮点原值，区分驻留截止与刚刚超时的相邻时刻。"""
    device = entry.get("device_id") or entry.get("actuator_id") or "-"
    occupied = entry.get("occupied_slots") or {}
    wafers = "/".join(occupied.values()) or entry.get("wafer_id") or "-"
    number = f"#{entry['action_id']}" if entry.get("action_id") is not None else "-"
    return _columns(f"[t={str(entry['time']):>5} s]", device, wafers, number, _event_text(entry) + _slot(entry))
