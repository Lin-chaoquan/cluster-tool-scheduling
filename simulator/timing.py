"""将以秒给出的业务工时换算为 SimPy 时钟上的绝对时刻。"""
from decimal import Decimal

import simpy


def add_seconds(start_s: float, duration_s: float) -> float:
    """按输入的十进制秒数求和，最后一次转换为时钟值，不使用时间容差。"""
    if type(start_s) is int and type(duration_s) is int:
        return start_s + duration_s
    return float(Decimal(str(start_s)) + Decimal(str(duration_s)))


def wait_until(env: simpy.Environment, at_s: float):
    """SimPy 按相对延迟排队。若先减再加不能还原目标，分两段使末次相减精确。"""
    delay_s = at_s - env.now
    if env.now + delay_s != at_s:
        yield env.timeout(delay_s / 2)
    yield env.timeout(at_s - env.now)
