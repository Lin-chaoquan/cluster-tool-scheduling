"""单片时序回归专用路径。"""
from simulator.topology import PM_INDEX


def _route(recipe, pm_a, pm_b, locks, inbound, outbound):
    yield "EFEM", "LOAD", recipe
    for actuator_id, source_id, destination_id in [
        ("TMA", locks["load_port_id"], pm_a), ("TMA", pm_a, inbound),
        ("TMB", inbound, pm_b), ("TMB", pm_b, outbound),
        ("TMA", outbound, locks["unload_port_id"]),
    ]:
        yield actuator_id, "PICK", source_id
        yield actuator_id, "ROTATE", destination_id
        yield actuator_id, "PLACE", destination_id
    yield "EFEM", "EXIT", None


def verify_path(env, recipe, pm_a, pm_b):
    """只发送环境允许的动作。最后一片回盒后继续等待本批必要清洁。"""
    # 固定验收路径选首站进槽、末站退槽，设备名称及两只锁腔的角色取自本次拓扑。
    rules = env.get_rules()
    inbound = rules["TBS"]["inbound_slots"][0]
    outbound = rules["TBS"]["outbound_slots"][-1]
    route = _route(recipe, pm_a, pm_b, rules["LL"], inbound, outbound)
    pending = next(route)
    while True:
        actions = {}
        if pending:
            actuator_id, action, target = pending
            candidates = env.get_actions()
            if (action, target) in candidates[actuator_id]:
                actions[actuator_id] = (action, target)
                pending = next(route, None)
            elif action == "PICK" and ("ROTATE", target) in candidates[actuator_id]:
                # 已对准、正在执行动作或规则禁止提前空转时，不会出现该候选。
                actions[actuator_id] = ("ROTATE", target)
            # TMA 放完进片后，可在 TMB 搬运前或搬运期间提前对准退片口。
            if actuator_id == "TMB" and ("ROTATE", outbound) in candidates["TMA"]:
                actions["TMA"] = ("ROTATE", outbound)

        _, _, done, blocked, info = env.step(actions)
        metrics = env.get_metrics()
        if metrics["processing_interruptions"]:
            raise RuntimeError(f"第 {info['time']} 秒加工中断，须先回盒重投，停止正常单片路径验收")
        if metrics["damaged_count"]:
            raise RuntimeError(f"第 {info['time']} 秒发生晶圆损坏或报废，停止正常单片路径验收")
        if blocked:
            raise RuntimeError(f"第 {info['time']} 秒路径受阻，待执行动作 {pending}")
        if done:
            if pending:
                raise RuntimeError(f"单片路径提前终止，待执行动作 {pending}")
            return metrics


def demo_report(env, *, demo=None):
    """在验收结果中同时展示规则的来源状态及本次运行的实际参数。"""
    if demo is None:
        demo = dict(recipe="single", pm_a="PM2", pm_b="PM6")
    recipe = demo["recipe"]
    obs = env.observe()
    if recipe not in obs["F"] or not obs["F"][recipe][0]:
        raise ValueError(f"单片验收批次中没有配方 {recipe}")
    times = obs["P"][list(obs["F"]).index(recipe)]
    for pm in (demo["pm_a"], demo["pm_b"]):
        if pm not in PM_INDEX or not times[PM_INDEX[pm]]:
            raise ValueError(f"配方 {recipe} 与验收腔室 {pm} 不兼容")
    rules = env.get_rules()
    empty = rules["TM"]["empty_rotation"]
    return {
        "空手旋转规则": {
            "状态": "待确认" if empty["status"] == "pending_confirmation" else "已确认",
            "取片口尚未就绪时提前空转": "允许" if empty["allow_preposition"] else "禁止",
            "空转期间预约目标槽位": "是" if empty["reserve_target"] else "否",
            "空转用时（秒）": empty["duration_s"],
        },
        **verify_path(env, recipe, demo["pm_a"], demo["pm_b"]),
        "rules": rules,
    }
