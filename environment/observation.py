"""只读现场快照，统一生成调度观测。编码顺序显式固定，与设备枚举声明顺序无关。"""
from simulator import ClusterToolSimulator
from simulator.devices import EFEMState, LLState, PMState, TMState
from simulator.topology import STAGE_INDICES


EFEM_CODES = {
    EFEMState.IDLE: 0, EFEMState.TRANSPORTING: 1, EFEMState.PLACING: 2,
    EFEMState.UNLOADING: 3, EFEMState.FAULT: 4,
}
TM_CODES = {
    TMState.IDLE: 0, TMState.PICKING: 1, TMState.ROTATING: 2, TMState.PLACING: 3, TMState.FAULT: 4,
}
PM_CODES = {
    PMState.IDLE: 0, PMState.PROCESSING: 1, PMState.AWAITING_PICKUP: 2, PMState.CLEANING: 3,
    PMState.PROCESSING_PAUSED: 4, PMState.CLEANING_PAUSED: 5, PMState.AWAITING_DISPOSAL: 6,
    PMState.AWAITING_RETURN: 7,
}


def encode_wafer(wafer: dict, now: float, positions: tuple[str, ...], times: tuple[float, ...]) -> list[float]:
    """默认 29 维，依次为阶段、位置、等待与驻留计时、两阶段兼容工时统计。"""
    features = [int(wafer["completed_stages"] == stage) for stage in range(len(STAGE_INDICES) + 1)]
    features.extend(int(wafer["location_id"] == position) for position in positions)

    ready_at_s = wafer["ready_for_pickup_at_s"]
    deadline_s = wafer["residence_deadline_s"]
    waiting_s = 0 if ready_at_s is None else now - ready_at_s
    remaining_s = 0 if deadline_s is None else deadline_s - now
    features.extend([waiting_s, remaining_s, int(deadline_s is not None)])

    for indices in STAGE_INDICES:
        compatible = [times[index] for index in indices if times[index] > 0]
        features.extend([min(compatible), len(compatible)])
    return features


def _encode_resources(simulator: ClusterToolSimulator, devices: dict) -> dict:
    """LL 用目标气压，PM 用健康标志，TM 用实际持片标志。"""
    efem = devices["EFEM"]
    resources = {"EFEM": [EFEM_CODES[efem["state"]], int(efem["current_wafer_id"] is not None),
                          efem["remaining_time_s"]]}
    for device_id in simulator.transfer_modules:
        robot = devices[device_id]
        resources[device_id] = [TM_CODES[robot["state"]], int(robot["is_holding_wafer"]),
                                robot["remaining_time_s"]]
    for port_id in simulator.positions:
        if port_id not in simulator.ports:
            continue
        port = devices[port_id]
        remaining_s = port["remaining_time_s"]
        occupied = int(port["current_wafer_id"] is not None)
        if port_id in simulator.load_locks:
            targets_atmosphere = port["state"] in (LLState.ATMOSPHERIC, LLState.VENTING)
            targets_vacuum = port["state"] in (LLState.VACUUM, LLState.PUMPING_DOWN)
            resources[port_id] = [int(targets_atmosphere), int(targets_vacuum), remaining_s, occupied]
        elif port_id in simulator.process_modules:
            resources[port_id] = [PM_CODES[port["state"]], int(not port["is_faulted"]), remaining_s]
        else:
            resources[port_id] = [remaining_s, occupied]
    return resources


def observe(simulator: ClusterToolSimulator) -> dict:
    """从同一时刻的物理快照构造现场观测，W 与 wafers、recipe_row 逐行对应。"""
    snapshot = simulator.get_snapshot()
    now, wafers = snapshot["time"], snapshot["wafers"]
    devices = snapshot["devices"]
    foup = devices["FOUP"]
    total = foup["total_count"]
    recipes = simulator.recipes
    recipe_indices = {recipe_id: index for index, recipe_id in enumerate(recipes)}
    return dict(
        W=[encode_wafer(wafer, now, simulator.positions, recipes[wafer["recipe_id"]]) for wafer in wafers],
        recipe_row=[recipe_indices[wafer["recipe_id"]] for wafer in wafers],
        P=list(recipes.values()), F=simulator.get_entry_counts(),
        resources=_encode_resources(simulator, devices),
        G=[total, foup["finished_count"] / total, now],
        devices=devices, wafers=wafers, reserved=snapshot["reserved"],
        reserved_slots=snapshot["reserved_slots"], lock_actions=snapshot["lock_actions"],
        refill_after_pick=snapshot["refill_after_pick"], reentry=snapshot["reentry"],
    )
