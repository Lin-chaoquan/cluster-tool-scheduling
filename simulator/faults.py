"""预设 PM 故障只在约定时刻通知仿真器，时间表不进入现场快照。"""
from math import isfinite


def _build_fault_events(intervals, process_modules):
    """校验同腔故障区间。相邻区间共用端点时，先恢复再触发下一次故障。"""
    events = []
    last_recovery_s = {}
    for device_id, started_at_s, recovered_at_s in sorted(intervals):
        if (device_id not in process_modules
                or not all(type(value) in (int, float) and isfinite(value)
                           for value in (started_at_s, recovered_at_s))
                or not last_recovery_s.get(device_id, 0) <= started_at_s < recovered_at_s):
            raise ValueError("故障时间须有限、非负、同腔不重叠且恢复晚于发生")
        last_recovery_s[device_id] = recovered_at_s
        events.extend([(started_at_s, device_id, True), (recovered_at_s, device_id, False)])
    return sorted(events)


class FaultSchedule:
    """先由 SimPy 收集到时通知，等设备完成交接后再统一应用。"""

    def __init__(self, env, intervals, process_modules):
        self._due_notifications: list[tuple[str, bool]] = []
        self._scheduled_active: set[str] = set()
        self._manual_active: set[str] = set()
        for event_at_s, device_id, failed in _build_fault_events(intervals, process_modules):
            env.process(self._notify(env, event_at_s, device_id, failed))

    def _notify(self, env, event_at_s, device_id, failed):
        yield env.timeout(event_at_s - env.now)
        self._due_notifications.append((device_id, failed))

    def set_manual(self, device_id: str, failed: bool) -> bool:
        """维护手动来源，返回两种来源合并后的实际停机状态。"""
        if failed:
            self._manual_active.add(device_id)
        else:
            self._manual_active.discard(device_id)
        return failed or device_id in self._scheduled_active

    def apply_due(self, apply_fault):
        """预设恢复不能解除尚未结束的手动停机。"""
        for device_id, failed in self._due_notifications:
            if failed:
                self._scheduled_active.add(device_id)
            else:
                self._scheduled_active.discard(device_id)
            apply_fault(device_id, failed or device_id in self._manual_active)
        self._due_notifications.clear()

    def awaiting_recovery(self) -> bool:
        """仅当已发生的预设停机能够自动解除时，恢复才是可等待的有效事件。"""
        return bool(self._scheduled_active - self._manual_active)
