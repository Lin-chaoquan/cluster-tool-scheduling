"""从实际事件独立复核题面时序，适用于四组无故障、无损坏的验收场景。"""
from collections import defaultdict
from math import isclose

from tests.paired_path import paired_steps
from tests.path_matrix import iter_paths, path_steps
from tests.test_batch_validation import CASES, fixed_steps
from tests.test_paired_path import EXPECTED


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def _serial(recipes, batch):
    now = 0
    for index, (recipe, _) in enumerate(batch.values()):
        for duration, actions in fixed_steps(recipe, recipes[recipe], index == 0, index == len(batch) - 1):
            now += duration
            yield now, actions


def plans(case):
    """每项返回编号、批次、发令序列、手算工期和单片期望路径。"""
    recipes, serial_time = CASES[case]
    order = tuple(recipes)
    batch = {f"W{i+1:02}": (order[i % len(order)], 0) for i in range(25)}
    yield "serial", batch, _serial(recipes, batch), serial_time, None
    _, _, pair_time, tail = EXPECTED[case]
    yield "paired", batch, paired_steps(case), 12 * pair_time + tail, None
    for index, path in enumerate(iter_paths(case), 1):
        recipe, first, _, second, _ = path
        times = recipes[recipe]
        # 进退片 20 + 两次切压 20 + 五次搬运 100 + 两次缓冲 52。
        expected = 192 + times[int(first[2:]) - 1] + times[int(second[2:]) - 1]
        yield f"path-{index:03}", {"W01": (recipe, 0)}, path_steps(case, *path), expected, path


def check_candidates(obs, info, recipes):
    """持片时检查全部兼容旋转目标，防止脚本只走合法路径而漏掉错误放行的 PM。"""
    for actor, indices in (("TMA", range(1, 5)), ("TMB", range(5, 10))):
        robot = obs["devices"][actor]
        if not robot["held_wafer_id"] or robot["state"] != "IDLE":
            continue
        wafer = next(w for w in obs["wafers"] if w["wafer_id"] == robot["held_wafer_id"])
        if wafer["completed_stages"] != int(actor == "TMB"):
            continue
        times = recipes[wafer["recipe_id"]]
        expected = {f"PM{i}" for i in indices if times[i-1] and f"PM{i}" != robot["facing_port_id"]}
        actual = {p for action, p in info["candidates"][actor] if action == "ROTATE"}
        require(actual == expected, f"{info['time']} s {actor} 旋转候选 {actual}，预期 {expected}")


def _check_actions(events):
    """校验每次搬运、空手旋转和切压的实际时长及端点。允许批次结束时空 LL-B 正在复位。"""
    durations = {"LOAD": 15, "LOAD_LAST": 15, "EXIT": 5, "PICK": 5, "PLACE": 5, "ROTATE": 10}
    ends = {"pick_completed": "PICK", "place_completed": "PLACE", "rotation_completed": "ROTATE"}
    actions, switches = {}, {}
    for entry in events:
        kind, at, key = entry["event"], entry["time"], entry.get("action_id")
        device = entry.get("device_id")
        if kind in durations:
            require(key not in actions, f"重复动作 {key}")
            actions[key] = entry
        elif kind == "placement":
            start = actions[key]
            require(at == start["time"] + 12 and start["slot_id"] == entry["slot_id"],
                    f"动作 {key} 进片运输或放片槽位错误")
        elif kind == "transfer" or kind in ends:
            start = actions.pop(key)
            require(at == start["time"] + durations[start["event"]] and device == start["actuator_id"]
                    and entry["wafer_id"] == start["wafer_id"] and entry["slot_id"] == start["slot_id"],
                    f"动作 {key} 工时、执行器、晶圆或槽位不匹配")
            if kind in ends:
                require(ends[kind] == start["event"] and entry["port_id"] == start["target"],
                        f"动作 {key} 交接端口错误")
            else:
                require(entry["location_id"] == start["destination_id"], f"动作 {key} 进退片位置错误")
        elif kind == "switch":
            require(device not in switches, f"{device} 重复切压")
            switches[device] = entry
        elif kind == "pressure_changed":
            start = switches.pop(device)
            require(at == start["time"] + 10 and start["state"] == entry["state"]
                    and start["occupied_slots"] == entry["occupied_slots"], f"{device} 切压异常")
    require(not actions, f"未结束的动作 {list(actions)}")
    for device, start in switches.items():
        require(device == "LL-B" and not start["occupied_slots"] and start["time"] == events[-1]["time"],
                f"{device} 未完成必要切压")


def related_ids(entry):
    """同一次切压可能携带两片，两个片号都要能查到该事件。"""
    slots = entry.get("occupied_slots")
    if slots:
        return list(slots.values())
    return [entry["wafer_id"]] if entry.get("wafer_id") else []


def review(env, events, recipes, batch, expected_s, path=None):
    """逐片交叉核对实际端口、工时、驻留、清洁、库存及批次指标。"""
    _check_actions(events)
    metrics = env.get_metrics()
    require(metrics["all_successful"] and metrics["completed"] == len(batch)
            and metrics["makespan_s"] == expected_s and metrics["residence_violation_count"] == 0
            and metrics["damaged_count"] == 0, f"批次结果异常，预计 {expected_s} s，实际 {metrics}")
    require(isclose(metrics["wph"], 3600 * len(batch) / expected_s), "良品 WPH 不符")
    indexed = defaultdict(lambda: defaultdict(list))
    for event in events:
        for key in related_ids(event):
            indexed[key][event["event"]].append(event)
    history, rows = env.get_wafer_history(), []
    busy, intervals = defaultdict(int), defaultdict(list)
    for key, (recipe, _) in batch.items():
        record = indexed[key]
        times = recipes[recipe]
        first, second = record["processing_started"]
        inbound, outbound = record["buffer_started"]
        p1, p2 = first["device_id"], second["device_id"]
        buf_in, buf_out = inbound["device_id"], outbound["device_id"]
        if path:
            require(path == (recipe, p1, buf_in, p2, buf_out), f"{key} 未走指定路径")
        require(buf_in in ("TBS-A.IN", "TBS-B.IN") and buf_out in ("TBS-A.OUT", "TBS-B.OUT"),
                f"{key} 缓冲方向错误")
        route = ["LL-A", p1, buf_in, p2, buf_out, "LL-B"]
        robots = ["TMA", "TMA", "TMB", "TMB", "TMA"]
        for kind, ports in (("pick_completed", route[:-1]), ("place_completed", route[1:])):
            moves = record[kind]
            require([e["port_id"] for e in moves] == ports and [e["device_id"] for e in moves] == robots,
                    f"{key} {kind} 路径错误")
        load, returned = record["transfer"]
        pump, vent = record["pressure_changed"]
        require(load["location_id"] == "LL-A" and pump["state"] == "PUMPING_DOWN"
                and load["time"] <= pump["time"] - 10 <= pump["time"] <= record["PICK"][0]["time"]
                and record["place_completed"][-1]["time"] <= vent["time"] - 10
                and vent["state"] == "VENTING" and vent["time"] <= returned["time"] - 5
                and returned["location_id"] == "FOUP", f"{key} 切压与交接次序不符")
        row = {"晶圆": key, "配方": recipe, "出盒": load["time"] - 15, "进片槽": load["slot_id"],
               "入锁腔": load["time"], "真空就绪": pump["time"]}
        for kind in ("processing_completed", "cleaning_started", "cleaning_completed", "buffer_ready"):
            require(len(record[kind]) == 2, f"{key} {kind} 事件数错误")
        for i, (stage, pm, buf, duration, label) in enumerate((
                ("首道", first, inbound, 50, "进缓冲"), ("末道", second, outbound, 2, "退缓冲"))):
            name, start = pm["device_id"], pm["time"]
            index = int(name[2:]) - 1
            end, clean, ready = (record[kind][i] for kind in
                                 ("processing_completed", "cleaning_started", "cleaning_completed"))
            require(all(e["device_id"] == name for e in (end, clean, ready))
                    and (index < 4) == (i == 0) and times[index] > 0
                    and record["place_completed"][2*i]["time"] == start
                    and end["time"] - start == times[index], f"{key} {name} 兼容性或实际工时错误")
            left = record["pick_completed"][2*i+1]["time"]
            stay = left - end["time"]
            require(5 <= stay <= 30 and end["residence_deadline_s"] == end["time"] + 30
                    and left == clean["time"] and ready["time"] == left + 50,
                    f"{key} {name} 驻留或清洁错误")
            busy[name] += times[index] + 50
            intervals[name].append((start, ready["time"]))
            buffered = record["buffer_ready"][i]
            require(buf["time"] == record["place_completed"][2*i+1]["time"]
                    and buffered["device_id"] == buf["device_id"]
                    and buffered["time"] == buf["time"] + duration
                    and buffered["time"] <= record["PICK"][2*i+2]["time"], f"{key} {label}时序错误")
            row.update({stage: name, stage+"开工": start, stage+"完工": end["time"], stage+"驻留": stay,
                        stage+"离腔": left, stage+"清洁结束": ready["time"], label: buf["device_id"],
                        label+"开始": buf["time"], label+"就绪": buffered["time"]})
        row.update({"退片槽": returned["slot_id"], "回气完成": vent["time"], "回盒": returned["time"]})
        h = history[key]
        require(h["is_returned"] and h["recipe_id"] == recipe and h["entered_at_s"] == row["出盒"]
                and h["returned_at_s"] == row["回盒"] and h["completed_stages"] == 2,
                f"{key} 里程碑或库存错误")
        rows.append(row)
    for name, utilization in metrics["pm_utilization"].items():
        periods = sorted(intervals[name])
        require(all(a[1] <= b[0] for a, b in zip(periods, periods[1:])), f"{name} 清洁结束前接片")
        require(isclose(utilization, busy[name] / expected_s), f"{name} 利用率不符")
    return rows
