"""直接在编辑器内审查一批仿真。时间和事件顺序均来自本次轨迹。"""
import json
from pathlib import Path

from environment.event_text import event_description


def _span(start, end):
    """逐片表中的起止时刻是绝对秒数，括号内为该段实际用时。"""
    return f"{start}–{end}（{end - start} s）"


def _wafer_lines(rows, events):
    """同时列出物理缓冲耗时及就绪后等待，避免误算 PM 驻留。"""
    pickups = {(e["wafer_id"], e["source_id"]): e["time"] for e in events
               if e["event"] == "PICK" and e.get("source_id")}
    order = {w["晶圆"]: i for i, w in enumerate(sorted(rows, key=lambda w: w["回盒"]), 1)}
    for w in rows:
        wafer = w["晶圆"]
        yield ""
        yield (f"[{wafer}]  配方 {w['配方']}    出盒 {w['出盒']} s    回盒 {w['回盒']} s"
               f"（第 {order[wafer]} 片）    在制 {w['回盒'] - w['出盒']} s")
        yield f"  进片    {w['进片槽']:<10}  入腔 {w['入锁腔']}    真空就绪 {w['真空就绪']}"
        for stage, buf in (("首道", "进缓冲"), ("末道", "退缓冲")):
            process = _span(w[stage + "开工"], w[stage + "完工"])
            clean = _span(w[stage + "离腔"], w[stage + "清洁结束"])
            yield (f"  {stage}    {w[stage]:<10}  {process}    驻留 {w[stage + '驻留']} s"
                   f"    清洁 {clean}")
            ready = w[buf + "就绪"]
            picked = pickups.get((wafer, w[buf]))
            wait = "" if picked is None else f"    就绪后等取 {picked - ready} s"
            yield f"  {buf}  {w[buf]:<10}  {_span(w[buf + '开始'], ready)}{wait}"
        yield f"  退片    {w['退片槽']:<10}  回气完成 {w['回气完成']}    回盒 {w['回盒']}"


def _event_lines(events):
    """同刻只写一个时间标题。E 对应事件序号，D 对应触发返回的决策行。"""
    last_time, decision = None, 0
    for seq, event in enumerate(events, 1):
        if event["time"] != last_time:
            last_time = event["time"]
            yield f"[t={last_time} s]"
        label = event.get("device_id") or event.get("actuator_id") or "SYS"
        if event["event"] == "boundary":
            decision += 1
            label = f"D{decision:03d}"
        alert = event["event"] in {"fault", "damaged", "place_rejected", "return_required", "scrapped"}
        marker = "!" if alert or event.get("reason") == "blocked" else " "
        yield f" {marker} E{seq:04d}  {label:<10}  {event_description(event)}"


def _decision_lines(steps):
    """保留联合发令和计划偏差，完整候选仍可在 decisions.csv 中查看。"""
    for number, step in enumerate(steps, 1):
        commands = json.loads(step["联合动作"])
        names = [f"{actor} {name}" + (f" {target}" if target is not None else "")
                 for actor, (name, target) in commands.items()]
        actual, planned = step["实际返回_s"], step["指定返回_s"]
        result = f"{actual} s" if actual is not None else "未返回"
        if planned is not None and actual != planned:
            result += f"（计划 {planned} s）"
        span = f"{step['发令_s']} → {result}"
        yield f"  D{number:03d}  {span:<16}  {' · '.join(names) or '等待'}"


def write_review(directory, events, rows, steps, metrics):
    """为已完成或中途失败的整批轨迹生成独立的 UTF-8 复核文本。"""
    directory = Path(directory)
    makespan = metrics.get("makespan_s")
    case = {"single": "单 Run", "mix1": "混 Run 1", "mix2": "混 Run 2", "mix3": "混 Run 3"}
    mode = {"serial": "逐片串行", "paired": "双片并行"}
    title = case.get(directory.parent.name, directory.parent.name)
    elapsed = "未完工" if makespan is None else f"{makespan} s"
    lines = [
        f"任务一  /  {title}  /  {mode.get(directory.name, directory.name)}",
        f"工期 {elapsed}    良品 {metrics.get('completed', '—')}/{metrics.get('total', '—')} 片"
        f"    驻留违规 {metrics.get('residence_violation_count', '—')} 次"
        f"    损坏 {metrics.get('damaged_count', '—')} 片",
        "",
        "01  逐片核对    单位为秒，驻留截至实际离腔。按 [片号] 搜索。",
    ]
    if not rows:
        lines.append("  未生成经核对的逐片记录。可查看下方已发生事件及末次发令。")
    lines.extend(_wafer_lines(rows, events))
    lines.extend(["", f"02  事件顺序    共 {len(events)} 条    E 对应 events.csv 序号，# 为动作号。",
                  "    搜索 [t=时刻 s] 定位现场。! 标记异常，D 对应下方发令与返回。", ""])
    lines.extend(_event_lines(events))
    lines.extend(["", f"03  发令与返回    共 {len(steps)} 步    完整候选见 raw/decisions.csv。",
                  "  序号  发令 → 实际返回   联合指令"])
    lines.extend(_decision_lines(steps))
    (directory / "review.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
