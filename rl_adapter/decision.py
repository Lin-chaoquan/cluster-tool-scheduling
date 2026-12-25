"""只通过统一环境推进时间。一次联合决策只发一次指令，之后最多追加空等待。"""
from math import fsum


_DELTA_KEYS = (
    "completed", "residence_violation_count", "residence_overtime_s", "damaged_count",
    "disposed_count", "processing_interruptions", "fault_returns",
)


def _ready_wait_s(before, after, start, end, events):
    """累计就绪等待的晶圆秒数，包含同一锁腔内已就绪的第二片。

    只有区间起点能启动取片，取片时即停计。区间内新就绪的晶圆由终点快照给出。
    唯一会在区间中途撤销就绪的情况是带余片切压，按实际切压开始时刻截断。
    """
    waits = [end - max(start, w["ready_for_pickup_at_s"]) for w in after["wafers"]
             if w["ready_for_pickup_at_s"] is not None]
    initially_ready = {w["wafer_id"] for w in before["wafers"]
                       if w["ready_for_pickup_at_s"] is not None}
    for event in events:
        if event["event"] == "switch":
            for wafer_id in event["occupied_slots"].values():
                if wafer_id in initially_ready:
                    waits.append(event["time"] - start)
                    initially_ready.remove(wafer_id)
    return fsum(waits)


def _only_wait(info):
    """提前旋转属于有效选择。异常、指定时刻及完工一律交回调用方。"""
    return (info["reason"] == "event" and info["progress"]["status"] == "pending_event"
            and all(name == "WAIT" for choices in info["candidates"].values() for name, _ in choices))


def advance(env, commands, *, next_decision_at, auto_wait):
    """汇总实际区间，不读未来故障表，不在适配层定义奖励。"""
    before = env.observe()
    initial = env.get_metrics()
    cursor = env.get_log_size()
    raw, reward, done, truncated, info = env.step(commands, next_decision_at=next_decision_at)
    skipped = 0
    while auto_wait and next_decision_at is None and _only_wait(info):
        raw, extra, done, truncated, info = env.step({})
        reward += extra
        skipped += 1

    final = env.get_metrics()
    events = env.get_logs(cursor)
    start, end = initial["elapsed_s"], info["time"]
    interval = {key: final[key] - initial[key] for key in _DELTA_KEYS}
    interval["ready_wait_s"] = _ready_wait_s(before, raw, start, end, events)
    # 一个区间中途不会发取片命令，新完工的晶圆在区间结束时仍必定位于对应 PM。
    wafers = {w["wafer_id"]: w for w in raw["wafers"]}
    interval["completed_stages"] = [
        dict(time_s=e["time"], wafer_id=e["wafer_id"], pm_id=e["device_id"],
             stage=wafers[e["wafer_id"]]["completed_stages"])
        for e in events if e["event"] == "processing_completed"
    ]
    info.update(dt=end - start, auto_wait_steps=skipped, interval=interval)
    return raw, reward, done, truncated, info
