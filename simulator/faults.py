"""将外部故障时间表转换为确定性事件。"""
from math import isfinite


def schedule(intervals, devices):
    events = []
    last = {}
    for pm, start, end in sorted(intervals):
        if (pm not in devices or not all(map(isfinite, (start, end)))
                or not 0 <= start < end or start < last.get(pm, 0)):
            raise ValueError("故障时间须有限、非负、同腔不重叠且恢复晚于发生")
        last[pm] = end
        events.extend([(start, pm, True), (end, pm, False)])
    return sorted(events)
