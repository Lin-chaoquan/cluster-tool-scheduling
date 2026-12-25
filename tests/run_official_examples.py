"""运行题面四组配方，保存可复查的逐事件与逐片记录。用 python -m tests.run_official_examples 启动。"""
import csv
import json
from datetime import datetime
from pathlib import Path

from environment import ClusterToolEnv
from environment.event_text import EVENT_HEADER, event_detail, format_event
from simulator.config import load_config
from tests.official_checks import check_candidates, plans, related_ids, require, review
from tests.review_text import write_review
from tests.test_batch_validation import CASES
from tests.test_decimal_timing import run_probe


CASES_CN = {"single": "单 Run", "mix1": "混 Run 1", "mix2": "混 Run 2", "mix3": "混 Run 3"}
MODES = {"serial": "逐片串行", "paired": "双片并行"}
PROBES = {"early": "提前一个浮点刻度取出", "exact": "恰好 30 秒取出",
          "late": "晚一个浮点刻度取出", "fault": "加工完成与故障同刻"}


def write_csv(file, rows):
    """保留事件发生顺序，使用带 BOM 的 UTF-8，方便 Windows 表格工具打开。"""
    if rows:
        with file.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _timeline(events, initial_count=None):
    """每条事件有稳定的 E 号。按日志边界关联 D 号，避免同刻返回和再次发令混步。"""
    trace, decision = [], 1
    for i, e in enumerate(events, 1):
        step = decision if initial_count is not None and i > initial_count else None
        trace.append([i, e["time"], e.get("device_id") or e.get("actuator_id") or "",
                      related_ids(e), e["event"], event_detail(e), e.get("action_id"),
                      e.get("slot_id"), step])
        if e["event"] == "boundary":
            decision += 1
    return trace


def _decisions(steps):
    """候选属于返回现场，不能当作本步发令前的可选动作。"""
    return [[s["发令_s"], s["指定返回_s"], s["实际返回_s"], s["原因"],
             json.loads(s["联合动作"]), json.loads(s["返回时可选动作"]) if s["返回时可选动作"] else None]
            for s in steps]


def _command(command):
    if not command:
        return ""
    name, target = command
    return name if target is None else f"{name} {target}"


def _wafer_summary(w):
    def process(stage):
        return f"{w[stage]} {w[stage+'开工']}–{w[stage+'完工']}"

    return {"晶圆": w["晶圆"], "配方": w["配方"], "出盒": w["出盒"], "回盒": w["回盒"],
            "在制_s": w["回盒"] - w["出盒"], "进片槽": w["进片槽"], "首道加工_s": process("首道"),
            "首道驻留_s": w["首道驻留"], "进缓冲": w["进缓冲"], "末道加工_s": process("末道"),
            "末道驻留_s": w["末道驻留"], "退缓冲": w["退缓冲"], "退片槽": w["退片槽"]}


def _save_batch(directory, events, rows, steps, metrics, trace, decisions):
    directory.mkdir()
    # 原三张表保留原字段和逐事件载荷，阅读版省去转义 JSON 与重复的时间设备前缀。
    raw = directory / "raw"
    raw.mkdir()
    write_csv(raw / "wafers.csv", rows)
    write_csv(raw / "decisions.csv", steps)
    write_csv(raw / "events.csv", [
        {"序号": i, "时刻_s": t, "设备": d, "关联片号": " ".join(ids), "事件": kind,
         "动作号": e.get("action_id"), "过程": format_event(e), "原始事件": _json(e)}
        for (i, t, d, ids, kind, *_), e in zip(trace, events, strict=True)
    ])
    write_csv(directory / "wafers.csv", [_wafer_summary(w) for w in rows])
    write_csv(directory / "events.csv", [
        {"序号": i, "时刻_s": t, "决策步": step, "设备": d, "关联片号": " ".join(ids),
         "动作号": action_id, "槽位": slot, "过程": detail, "事件": kind}
        for i, t, d, ids, kind, detail, action_id, slot, step in trace
    ])
    write_csv(directory / "decisions.csv", [
        {"决策步": i, "发令_s": start, **{a: _command(commands.get(a)) for a in ("EFEM", "TMA", "TMB")},
         "指定返回_s": planned, "实际返回_s": end, "间隔_s": end - start if end is not None else None,
         "原因": reason}
        for i, (start, planned, end, reason, commands, _) in enumerate(decisions, 1)
    ])
    write_review(directory, events, rows, steps, metrics)
    (directory / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def _run(directory, case, name, batch, plan, expected, path):
    recipes = CASES[case][0]
    env = ClusterToolEnv(recipes=recipes, batch=batch, check_invariants=True)
    initial_count = env.get_log_size()
    steps, rows, error = [], [], ""
    title = MODES.get(name) or " → ".join(path)
    now = 0
    try:
        for until, actions in plan:
            step = {"发令_s": now, "联合动作": _json(actions), "指定返回_s": until,
                    "实际返回_s": None, "原因": "", "返回时可选动作": ""}
            steps.append(step)
            obs, _, done, blocked, info = env.step(actions, next_decision_at=until)
            now = info["time"]
            step.update({"实际返回_s": now, "原因": info["reason"], "返回时可选动作": _json(info["candidates"])})
            require(not blocked and now == until, f"期望 {until} s，实际 {now} s，{info['reason']}")
            check_candidates(obs, info, recipes)
        require(done, "固定轨迹结束后批次仍未完成")
        rows = review(env, env.get_logs(), recipes, batch, expected, path)
    except Exception as exc:
        # 单条轨迹失败也保留现场，让其他场景继续运行。总入口在报告写完后返回非零。
        error = f"{type(exc).__name__} {exc}"
        (directory / f"{name}-failure.json").write_text(
            _json(dict(error=error, steps=steps, obs=env.observe())), encoding="utf-8")
    metrics, events = env.get_metrics(), env.get_logs()
    trace = _timeline(events, initial_count)
    decisions = _decisions(steps)
    if path:
        log = directory / "paths" / f"{name}.txt"
        header = f"{CASES_CN[case]} · {name} · {title}    参考工期 {expected} s    {error or '通过'}"
        log.write_text("\n".join([header, EVENT_HEADER, *map(format_event, events),
                                  _json(metrics)]) + "\n", encoding="utf-8")
    else:
        _save_batch(directory / name, events, rows, steps, metrics, trace, decisions)
    return dict(case=case, name=name, title=title, expected=expected, error=error, metrics=metrics,
                rows=rows, trace=trace, decisions=decisions)


def _probe(directory, name):
    try:
        env = run_probe(name)
        events = env.get_logs()
        trace = _timeline(events)
        metrics = env.get_metrics()
        require(metrics["damaged_count"] == metrics["residence_violation_count"] == int(name == "late")
                and metrics["processing_interruptions"] == 0, "判损或中断次数错误")
        error = ""
    except Exception as exc:
        events, trace, metrics, error = [], [], {}, f"{type(exc).__name__} {exc}"
    lines = [PROBES[name], EVENT_HEADER, *map(format_event, events), error or "符合预期", _json(metrics)]
    (directory / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(name=name, title=PROBES[name], trace=trace, error=error)


def _summary(runs):
    for r in runs:
        m = r["metrics"]
        yield {"场景": CASES_CN[r["case"]], "编号": r["name"], "方式或路径": r["title"],
               "核对": r["error"] or "通过", "实测_s": m["makespan_s"], "手算_s": r["expected"],
               "良品": m["completed"], "损坏": m["damaged_count"], "驻留违规": m["residence_violation_count"],
               "每小时良品": round(m["wph"], 4), "事件数": len(r["trace"])}


def _write_report(output, data):
    """打包为可离线打开的单文件。数据中的标签不能提前结束 script 元素。"""
    template = Path(__file__).with_name("official_report.html")
    html = template.read_text(encoding="utf-8")
    program = template.with_suffix(".js").read_text(encoding="utf-8")
    html = html.replace("{{SCRIPT}}", program).replace("{{DATA}}", _json(data).replace("<", r"\u003c"))
    (output / "index.html").write_text(html, encoding="utf-8")
    guide = [
        "# 任务一 · 轨迹复核", "", data["created"], "",
        "用浏览器打开 [离线报告](index.html)，或在编辑器里直接打开下表的逐片记录。"
        "报告先显示异常项，全部通过时先展示混 Run 1 的双片并行。时间单位为秒。", "",
        "| 场景 | 模式 | 核对 | 实测 / 手算 | 记录 |", "| --- | --- | --- | --- | --- |",
    ]
    for r in data["runs"]:
        if r["name"] not in MODES:
            continue
        folder = f"{r['case']}/{r['name']}"
        actual = r["metrics"]["makespan_s"]
        guide.append(f"| {CASES_CN[r['case']]} | {r['title']} | {'异常' if r['error'] else '通过'} "
                     f"| {actual if actual is not None else '—'} / {r['expected']} "
                     f"| [审查文本]({folder}/review.txt) · [事件]({folder}/events.csv) "
                     f"· [决策]({folder}/decisions.csv) · [原始表]({folder}/raw/) |")
    guide.extend(["", "文本中 E 为事件序号，D 为决策步，# 为动作号。用片号或时间检索时注意空手旋转没有片号。",
                  "", "每批目录的三张 CSV 适合浏览。原字段、27 列晶圆里程碑、完整候选和事件 JSON "
                  "保留在 raw/ 同名文件中。候选属于实际返回时的现场。",
                  "", "[汇总](summary.csv) 和 [输入](inputs.json) 对应本次固定测试轨迹。"
                  "单片路径在各场景的 paths/ 下，局部边界检查在 timing/ 下。"])
    (output / "README.md").write_text("\n".join(guide) + "\n", encoding="utf-8")


def generate(root):
    """每次使用独立目录，保留旧结果及当次的输入配置。"""
    now = datetime.now().astimezone()
    output = Path(root) / now.strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(f"输出目录 {output.resolve()}", flush=True)
    models, settings, _ = load_config()
    inputs = dict(created_at=now.isoformat(), models=models, settings=settings,
                  cases={name: recipes for name, (recipes, _) in CASES.items()},
                  batch="25 片，全部 0 秒释放，混合组 A/B 交替 13/12，主场景不注入故障",
                  commands="decisions.csv 每行是一组联合指令，发令时刻和返回时刻均为绝对秒数")
    (output / "inputs.json").write_text(json.dumps(inputs, ensure_ascii=False, indent=2), encoding="utf-8")
    runs = []
    for case in CASES:
        directory = output / case
        (directory / "paths").mkdir(parents=True)
        group = [_run(directory, case, *plan) for plan in plans(case)]
        runs.extend(group)
        print(CASES_CN[case], "通过", sum(not r["error"] for r in group), "/", len(group), flush=True)
    (output / "timing").mkdir()
    probes = [_probe(output / "timing", name) for name in PROBES]
    write_csv(output / "summary.csv", list(_summary(runs)))
    data = dict(created=now.strftime("%Y-%m-%d %H:%M:%S %z"), labels=CASES_CN, runs=runs, probes=probes,
                residence=models["PM"]["residence_limit_s"], clean=models["PM"]["clean_s"], cases=inputs["cases"])
    _write_report(output, data)
    print(f"离线复核 {output.resolve() / 'index.html'}")
    errors = [f"{r.get('case', 'timing')}/{r['name']} {r['error']}" for r in runs + probes if r["error"]]
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{len(runs)} 条完整轨迹、{len(probes)} 条局部轨迹均符合预期")
    return output


if __name__ == "__main__":
    generate(Path("outputs") / "official_examples")
