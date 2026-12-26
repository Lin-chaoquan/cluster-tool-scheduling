"""从当前批次已发生的日志重建甘特图，无需访问仿真时钟或未来事件。"""

_OPERATIONS = {
    "LOAD": "进片运输", "RELOAD": "重投运输", "EXIT": "退片",
    "PICK": "取片", "PLACE": "放片", "ROTATE": "旋转",
}
_RESULTS = {"transfer", "pick_completed", "rotation_completed", "place_completed", "place_rejected"}
_WAIT = {"AWAITING_PICKUP": "完工待取", "AWAITING_RETURN": "中断待回盒"}


def build_timeline(logs, now):
    """按日志顺序切换同一设备的活动。未结束的区间只绘制到 now 秒。

    wafers 是关联片号。清洁期间腔内无片，保留触发该次 WLC 的离腔片号。
    """
    bars = []
    active = {}

    def close(device):
        previous = active.pop(device, None)
        if previous is not None:
            previous.update(end=time, open=False)

    def start(device, kind, label, wafers, action_id=None):
        close(device)
        bar = dict(device=device, kind=kind, label=label, wafers=wafers,
                   start=time, end=now, open=True, action_id=action_id)
        active[device] = bar
        bars.append(bar)

    def update_lock(port, wafer, entering):
        # 进片在放片完成时入槽，TM 取片完成或 EFEM 退片开始时才腾空。
        occupants = active.get(port, {}).get("wafers", [])
        occupants = occupants + [wafer] if entering else [w for w in occupants if w != wafer]
        if occupants:
            start(port, "wait", "锁腔占用", occupants)
        else:
            close(port)

    for entry in logs:
        time = entry["time"]
        if time > now:
            break
        event = entry["event"]
        device = entry.get("actuator_id") or entry.get("device_id")
        wafer = entry.get("wafer_id")
        wafers = [wafer] if wafer is not None else []
        previous = active.get(device, {})
        action_id = entry.get("action_id")
        operation = event.partition("_")[0]
        if operation in _OPERATIONS:
            label = _OPERATIONS[operation]
            if operation == "EXIT":
                update_lock(entry["source_id"], wafer, False)
            if operation == "ROTATE":
                label = "持片旋转" if wafers else "空手旋转"
            route = f"{entry['source_id']} → {entry['destination_id']}"
            kind = "rotate" if operation == "ROTATE" else "transfer"
            start(device, kind, f"{label} · {route}", wafers, action_id)
        elif event == "placement" or event in _RESULTS:
            if previous.get("action_id") != action_id:
                continue
            close(device)
            port = entry["port_id"]
            if event == "placement":
                start(device, "transfer", f"进片放置 · {port}", wafers, action_id)
            elif ((event == "transfer" and entry["location_id"] == port)
                  or (event == "place_completed" and port.startswith("LL-"))):
                update_lock(port, wafer, True)
            elif event in ("pick_completed", "rotation_completed", "place_rejected") and wafers:
                start(device, "wait", "持片等待", wafers)
                if event == "pick_completed":
                    if port.startswith("LL-"):
                        update_lock(port, wafer, False)
                    elif port.endswith((".IN", ".OUT")):
                        close(port)
        elif event == "switch":
            label = "抽真空" if entry["state"] == "PUMPING_DOWN" else "回气"
            start(device, "pressure", label, list(entry["occupied_slots"].values()))
        elif event == "pressure_changed":
            close(device)
            if entry["occupied_slots"]:
                start(device, "wait", "锁腔占用", list(entry["occupied_slots"].values()))
        elif event == "buffer_started":
            start(device, "buffer", "进片缓冲" if device.endswith(".IN") else "退片缓冲", wafers)
        elif event == "buffer_ready":
            start(device, "wait", "缓冲待取", wafers)
        elif event == "processing_started":
            start(device, "process", "加工", wafers)
        elif event == "processing_completed":
            start(device, "wait", _WAIT["AWAITING_PICKUP"], wafers)
        elif event == "cleaning_started":
            start(device, "clean", "WLC 清洁", wafers)
        elif event == "cleaning_completed":
            close(device)
        elif event == "cleaning_deferred":
            start(device, "fault", "故障 · WLC 待启动", wafers)
        elif event == "fault":
            state = entry["current_state"]
            detail = "WLC 暂停" if state == "CLEANING_PAUSED" else _WAIT.get(state)
            label = f"故障 · {detail}" if detail else "故障"
            start(device, "fault", label, wafers or previous.get("wafers", []))
        elif event == "recovery":
            state = entry["current_state"]
            close(device)
            if state == "CLEANING":
                start(device, "clean", "WLC 清洁", previous.get("wafers", []))
            elif state in _WAIT:
                start(device, "wait", _WAIT[state], wafers)

    # 同刻自动切压、指令衔接等会产生零时长的过渡状态。
    return [bar for bar in bars if bar["open"] or bar["end"] > bar["start"]]
