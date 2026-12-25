"""单片晶圆的工艺进度、物理位置和质量。"""
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class WaferQuality(StrEnum):
    NORMAL = "normal"
    DAMAGED = "damaged"
    SCRAPPED = "scrapped"


@dataclass
class Wafer:
    """工艺阶段数在加工完成时增加。晶圆在搬运期间只有一个物理位置。"""

    wafer_id: str
    recipe_id: str
    release_at_s: float = 0
    completed_stages: int = 0
    location_id: str = "FOUP"
    ready_for_pickup_at_s: float | None = None  # 开始取片时停止累计就绪等待
    residence_deadline_s: float | None = None  # 取片完成、晶圆真正离腔时解除
    is_returned: bool = False
    damage_reason: str | None = None
    # 只记录已发生的全程里程碑。两次加工之间的转运、缓冲和停机均计入加工跨度。
    entered_at_s: float | None = None  # EFEM 从 FOUP 取片
    processing_started_at_s: float | None = None  # 首个 PM 开工
    processing_completed_at_s: float | None = None  # 第二阶段加工完成
    returned_at_s: float | None = None  # 良品实际回盒
    isolated_at_s: float | None = None  # 异常片实际清退
    # 加工中断后先退回 FOUP。只有重投片在兼容 PM 开工时才清除中断详情。
    return_required: bool = False
    interrupted_stage: int | None = None  # 1 或 2，已完工的阶段数保持不变
    remaining_processing_s: float | None = None
    interrupted_pm_id: str | None = None
    interruption_count: int = 0
    reentry_count: int = 0  # 已回盒并重新取得进片资格的次数
    last_return_to_foup_at_s: float | None = None

    def finish_fault_return(self, now: float) -> None:
        """实际退回 FOUP 后解除强制退片，保留本次中断的工序和剩余工时。"""
        if not self.return_required:
            raise ValueError("晶圆没有待完成的故障退片")
        if type(now) not in (int, float) or not isfinite(now) or now < self.release_at_s:
            raise ValueError("故障回盒时刻无效")
        self.return_required = False
        self.reentry_count += 1
        self.last_return_to_foup_at_s = now

    @property
    def quality(self) -> WaferQuality:
        """质量独立于物理位置，清退后仍保留损坏或报废的判定。"""
        if self.damage_reason is None:
            return WaferQuality.NORMAL
        if self.damage_reason == "processing_fault":
            return WaferQuality.SCRAPPED
        return WaferQuality.DAMAGED

    def get_snapshot(self) -> dict:
        """返回当前晶圆信息，按值保存工艺进度与驻留约束。"""
        return dict(wafer_id=self.wafer_id, recipe_id=self.recipe_id, location_id=self.location_id,
                    completed_stages=self.completed_stages, quality=self.quality.value,
                    damage_reason=self.damage_reason, release_at_s=self.release_at_s,
                    ready_for_pickup_at_s=self.ready_for_pickup_at_s,
                    residence_deadline_s=self.residence_deadline_s, is_returned=self.is_returned,
                    entered_at_s=self.entered_at_s, processing_started_at_s=self.processing_started_at_s,
                    processing_completed_at_s=self.processing_completed_at_s,
                    returned_at_s=self.returned_at_s, isolated_at_s=self.isolated_at_s,
                    return_required=self.return_required, interrupted_stage=self.interrupted_stage,
                    remaining_processing_s=self.remaining_processing_s,
                    interrupted_pm_id=self.interrupted_pm_id,
                    interruption_count=self.interruption_count, reentry_count=self.reentry_count,
                    last_return_to_foup_at_s=self.last_return_to_foup_at_s)
