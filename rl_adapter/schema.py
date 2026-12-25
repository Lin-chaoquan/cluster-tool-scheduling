"""任务一固定特征顺序。行号由这里的端口名决定，独立于场景配置的排列顺序。"""

from math import isfinite


DEFAULT_TIME_SCALE_S = 300.0

PM_IDS = tuple(f"PM{i}" for i in range(1, 10))
LL_IDS = ("LL-A", "LL-B")
TBS_IDS = ("TBS-A.IN", "TBS-A.OUT", "TBS-B.IN", "TBS-B.OUT")
# 同时作为 W 的 18 位位置编码。FOUP 仅出现于 EFEM 端点和配方库存。
RESOURCE_IDS = (*PM_IDS, *LL_IDS, *TBS_IDS, "TMA", "TMB", "EFEM")
ENDPOINTS = {
    "TMA": (*LL_IDS, *PM_IDS[:4], *TBS_IDS),
    "TMB": (*PM_IDS[4:], *TBS_IDS),
    "EFEM": ("FOUP", *LL_IDS),
}

# 强化学习编码的第 4 位为中断待回盒，不沿用原始观测中的加工暂停码。
PM_STATES = ("IDLE", "PROCESSING", "AWAITING_PICKUP", "CLEANING", "AWAITING_RETURN", "CLEANING_PAUSED")
TM_STATES = ("PICKING", "ROTATING", "PLACING", "IDLE")
EFEM_STATES = ("LOAD", "EXIT", "WAIT")
FEATURE_DIMS = {
    "W": 28, "P": 18, "F": 3, "G": 3, "PM": 8, "LL": 8, "TBS": 2,
    "TMA": 26, "TMB": 24, "EFEM": 11,
}


def validate_time_scale(time_scale_s: float) -> None:
    """只改变网络输入的量纲，物理仿真与所有带 _s 的字段仍以秒为单位。"""
    if type(time_scale_s) not in (int, float) or not isfinite(time_scale_s) or time_scale_s <= 0:
        raise ValueError("time_scale_s 必须是有限正数")
