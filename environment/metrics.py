"""统计当前仿真时刻的批次进度、产能、工艺腔利用率和驻留违规。"""
from simulator import ClusterToolSimulator
from simulator.devices import PMState
from simulator.wafer import WaferQuality


def get_metrics(simulator: ClusterToolSimulator) -> dict:
    """离腔后用实际超时替代在腔暂计值。PM 忙碌时间含加工与清洁，排除暂停。"""
    now = simulator.finished_at_s if simulator.finished_at_s is not None else simulator.now
    foup = simulator.foup
    completed = foup.finished_count
    violations = [seconds for _, _, seconds in simulator.recorder.residence_log if seconds > 0]
    violations.extend(
        now - wafer.residence_deadline_s for wafer in simulator.wafers.values()
        if wafer.residence_deadline_s is not None and now > wafer.residence_deadline_s
    )
    busy_time_s = {
        device_id: (chamber.get_total_time_in_state_s(PMState.PROCESSING)
                    + chamber.get_total_time_in_state_s(PMState.CLEANING))
        for device_id, chamber in simulator.process_modules.items()
    }
    return dict(
        elapsed_s=now,
        completed=completed,
        total=foup.total_count,
        completion_rate=completed / foup.total_count,
        makespan_s=simulator.finished_at_s,
        all_successful=simulator.finished_at_s is not None and foup.all_successful,
        wph=3600 * completed / now if now else 0,
        damaged_count=foup.damaged_count,
        disposed_count=foup.disposed_count,
        processing_interruptions=sum(wafer.interruption_count for wafer in simulator.wafers.values()),
        fault_returns=sum(wafer.reentry_count for wafer in simulator.wafers.values()),
        pending_reentry_count=len(foup.reentry_wafer_ids),
        scrapped_count=sum(wafer.quality is WaferQuality.SCRAPPED for wafer in simulator.wafers.values()),
        pm_utilization={device_id: seconds / now if now else 0 for device_id, seconds in busy_time_s.items()},
        residence_violation_count=len(violations),
        residence_overtime_s=sum(violations),
    )
