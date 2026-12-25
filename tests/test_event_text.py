"""按日志事实核对终端事件文本，保持时间精度和原始日志不变。"""
import unittest
from copy import deepcopy
from math import inf, nextafter

from environment import ClusterToolEnv
from environment.event_text import event_description, event_detail, format_event
from tests.single_path import verify_path
from simulator.actions import Action
from simulator.events import EventKind


class EventTextTests(unittest.TestCase):
    def test_table_and_standalone_descriptions(self):
        entry = dict(time=32.125, event="PICK", actuator_id="TMA", wafer_id="W01",
                     source_id="LL-A", destination_id="TMA", slot_id="LL-A.1", action_id=13)
        detail = event_detail(entry)
        self.assertEqual(detail, "W01 开始取片，LL-A → TMA")
        self.assertEqual(event_description(entry), detail + "（槽位 LL-A.1）  #13")
        line = format_event(entry)
        self.assertIn("32.125 s", line)
        self.assertEqual(line.count("W01"), 1)
        self.assertEqual(line.count("#13"), 1)
        self.assertEqual(len(format_event(dict(entry, wafer_id="片号\n01")).splitlines()), 1)
        batch = dict(time=40, event="pressure_changed", device_id="LL-A", wafer_id="W02",
                     state="PUMPING_DOWN", occupied_slots={"LL-A.2": "W02", "LL-A.1": "W03"})
        for render in (event_detail, event_description, format_event):
            self.assertIn("LL-A.2 W02、LL-A.1 W03", render(batch))
        self.assertIn("W02/W03", format_event(batch))

    def test_event_sink_receives_each_settled_fact_once_including_intermediate_events(self):
        received = []
        env = ClusterToolEnv(batch={"W": ("single", 0)}, on_event=received.append,
                             faults=[("PM1", 30.5, 40)])
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=25)
        self.assertEqual(received, env.get_logs())
        self.assertEqual([(e["time"], e["event"]) for e in received], [
            (0, "initialized"), (0, "release"), (0, "switch"), (0, "LOAD"),
            (10, "pressure_changed"), (12, "placement"), (15, "transfer"), (15, "switch"),
            (25, "pressure_changed"), (25, "boundary"),
        ])
        received[0]["total"] = 123
        self.assertEqual(env.get_logs()[0]["total"], 1)
        env.step({}, next_decision_at=35)
        self.assertEqual(received[-2]["time"], 30.5)
        self.assertEqual(received[-2]["event"], "fault")
        self.assertNotIn("恢复", format_event(received[-2]))
        received.clear()
        env.reset()
        self.assertEqual(received, env.get_logs())

    def test_log_reports_automatic_starts_at_the_handoff(self):
        env = ClusterToolEnv(batch={"W01": ("single", 0)})
        verify_path(env, "single", "PM2", "PM6")
        starts = [(r["time"], r["device_id"], r["event"], r["duration_s"]) for r in env.get_logs()
                  if r["event"] in {"processing_started", "buffer_started", "cleaning_started"}]
        self.assertEqual(starts, [
            (45, "PM2", "processing_started", 200), (250, "PM2", "cleaning_started", 50),
            (265, "TBS-A.IN", "buffer_started", 50), (335, "PM6", "processing_started", 300),
            (640, "PM6", "cleaning_started", 50), (655, "TBS-B.OUT", "buffer_started", 2),
        ])

    def test_cleaning_completion_is_linked_after_a_pause_without_holding_wafer(self):
        env = ClusterToolEnv(batch={"W01": ("single", 0)}, faults=[("PM6", 660, 680)])
        verify_path(env, "single", "PM2", "PM6")
        cleaned = [(e["device_id"], e["time"], e["wafer_id"]) for e in env.get_logs()
                   if e["event"] == "cleaning_completed"]
        self.assertEqual(cleaned, [("PM2", 300, "W01"), ("PM6", 710, "W01")])
        self.assertIsNone(env.observe()["devices"]["PM6"]["current_wafer_id"])
        self.assertEqual(next(e["slot_id"] for e in env.get_logs() if e["event"] == "placement"), "LL-A.1")

    def test_action_start_and_end_link_to_the_same_wafer(self):
        env = ClusterToolEnv(batch={"W01": ("single", 0)})
        verify_path(env, "single", "PM2", "PM6")
        logs = env.get_logs()
        before = deepcopy(logs)
        lines = [format_event(entry) for entry in logs]
        self.assertEqual(logs, before)
        for entry, line in zip(logs, lines):
            with self.subTest(event=entry["event"], time=entry["time"]):
                self.assertEqual(len(line.splitlines()), 1)
                self.assertNotIn("未识别", line)
                self.assertNotIn("None", line)
                for field in ("device_id", "actuator_id", "wafer_id", "port_id"):
                    if entry.get(field):
                        self.assertIn(entry[field], line)
                if entry.get("action_id") is not None:
                    self.assertIn(f"#{entry['action_id']}", line)
        self.assertTrue(any("FOUP → LL-A" in line and "配方 single" in line for line in lines))
        self.assertTrue(any("已回盒" in line and "W01" in line for line in lines))

    def test_event_labels_and_action_labels(self):
        labels = {
            "initialized": "初始化", "release": "释放", "switch": "开始抽真空",
            "pressure_changed": "抽真空完成", "placement": "运输完成",
            "transfer": "隔离区", "pick_completed": "取片完成", "rotation_completed": "对准",
            "place_completed": "放片完成", "place_rejected": "继续持片",
            "processing_started": "开始加工", "processing_completed": "加工完成",
            "buffer_started": "开始缓冲", "buffer_ready": "可取片",
            "cleaning_started": "开始 WLC", "cleaning_deferred": "待恢复",
            "cleaning_completed": "清洁完成", "fault": "发生故障", "recovery": "故障恢复",
            "damaged": "判损", "scrapped": "报废", "batch_completed": "批次完工",
            "boundary": "到达指定时刻",
            "LOAD": "进片", "EXIT": "退片", "PICK": "取片", "ROTATE": "持片旋转",
            "PLACE": "放片", "WAIT": "等待",
            "LOAD_LAST": "进片", "LOAD_REFILL": "补位", "RELOAD": "重投",
            "RELOAD_LAST": "重投", "RELOAD_REFILL": "补位",
            "PLACE_LAST": "放片", "EXIT_LAST": "退片",
            "return_required": "须先回盒", "fault_returned": "待重投",
        }
        self.assertFalse((set(EventKind) | set(Action)) - labels.keys())
        for kind, expected in labels.items():
            with self.subTest(kind=kind):
                text = format_event(dict(time=12.5, event=kind, wafer_id="W01", state="PUMPING_DOWN",
                                         residence_deadline_s=12, total=1, completed=0, disposed=1,
                                         load_port_id="LL-A", unload_port_id="LL-B", port_id="LL-A",
                                         location_id="ISOLATED", reason="decision", stage=2, remaining_s=10))
                self.assertTrue(text.startswith("[t= 12.5 s] "))
                self.assertIn(expected, text)

    def test_time_precision_and_no_prediction(self):
        deadline = 275.125
        entry = dict(time=245.125, event="processing_completed", device_id="PM1", wafer_id="W",
                     residence_deadline_s=deadline, future_fault=777, devices={"secret": True})
        completed = format_event(entry)
        self.assertIn("驻留截止时刻 275.125 s", completed)
        self.assertNotIn("777", completed)
        self.assertNotIn("secret", completed)
        first_late = nextafter(deadline, inf)
        damaged = format_event(dict(entry, time=first_late, event="damaged"))
        self.assertIn(f"t={first_late} s", damaged)
        self.assertIn("截止时刻 275.125 s", damaged)

    def test_cleaning_recovery_and_empty_rotation(self):
        recovery = format_event(dict(time=90, event="recovery", device_id="PM1", remaining_s=12.25,
                                     previous_state="CLEANING_PAUSED", current_state="CLEANING"))
        self.assertIn("清洁暂停 → 清洁中", recovery)
        self.assertIn("剩余工时 12.25 s", recovery)
        rotation = format_event(dict(time=1, event="ROTATE", actuator_id="TMA", wafer_id=None,
                                     source_id="PM1", destination_id="LL-A"))
        self.assertIn("空手旋转", rotation)
        self.assertIn("PM1 → LL-A", rotation)
        self.assertNotIn("取片", rotation)
