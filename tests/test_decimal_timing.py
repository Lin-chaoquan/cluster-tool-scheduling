"""按官方单 Run 工时检查小数发令、驻留边界和完工同刻故障。"""
import unittest
from math import inf, nextafter

from environment import ClusterToolEnv


def _neighbor(seconds: float, name: str) -> float:
    """取目标时刻或它相邻的一个可表示浮点数，不使用固定宽限。"""
    if name == "exact":
        return seconds
    return nextafter(seconds, -inf if name == "early" else inf)


def run_probe(name: str) -> ClusterToolEnv:
    """返回带完整日志的局部验收现场。故障组停在恢复时，驻留组停在清洁结束时。"""
    if name not in ("early", "exact", "late", "fault"):
        raise ValueError(f"未知计时场景 {name}")
    fault = name == "fault"
    env = ClusterToolEnv(batch={"W01": ("single", 0)}, check_invariants=True,
                         faults=[("PM1", 245.17, 250)] if fault else [])
    env.step({"EFEM": ("LOAD", "single")}, next_decision_at=25)
    env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=30)
    env.step({"TMA": ("ROTATE", "PM1")}, next_decision_at=40)
    env.step({}, next_decision_at=40.17 if fault else 40.04)
    obs, *_, info = env.step({"TMA": ("PLACE", "PM1")}, next_decision_at=250 if fault else 245.04)
    if fault:
        assert (info["time"], info["reason"]) == (245.17, "fault")
        assert obs["devices"]["PM1"]["state"] == "AWAITING_PICKUP"
        assert obs["devices"]["PM1"]["is_faulted"]
        assert ("PICK", "PM1") in info["candidates"]["TMA"]
        *_, info = env.step({})
        assert (info["time"], info["reason"]) == (250, "recovery")
    else:
        assert obs["wafers"][0]["residence_deadline_s"] == 275.04
        env.step({}, next_decision_at=_neighbor(270.04, name))
        obs, *_, info = env.step({"TMA": ("PICK", "PM1")})
        assert info["time"] == _neighbor(275.04, name)
        assert info["reason"] == ("damage" if name == "late" else "event")
        assert obs["devices"]["TMA"]["held_wafer_id"] == "W01"
        assert obs["devices"]["PM1"]["state"] == "CLEANING"
        *_, info = env.step({})
        assert info["time"] == _neighbor(325.04, name)
    return env


class DecimalTimingTests(unittest.TestCase):
    def test_pickup_at_and_around_deadline(self):
        for name in ("early", "exact", "late"):
            with self.subTest(name=name):
                env = run_probe(name)
                events = env.get_logs()
                expected = _neighbor(275.04, name)
                late = name == "late"
                self.assertEqual([e["time"] for e in events if e["event"] == "damaged"],
                                 [expected] if late else [])
                cleaning = [(e["event"], e["time"]) for e in events if e["event"].startswith("cleaning_")]
                self.assertEqual(cleaning, [("cleaning_started", expected),
                                            ("cleaning_completed", _neighbor(325.04, name))])
                self.assertEqual(env.observe()["devices"]["PM1"]["state"], "IDLE")
                metrics = env.get_metrics()
                self.assertEqual(metrics["damaged_count"], int(late))
                self.assertEqual(metrics["residence_violation_count"], int(late))
                self.assertEqual(metrics["residence_overtime_s"], max(0, expected - 275.04))

    def test_completion_before_fault_at_same_decimal_time(self):
        env = run_probe("fault")
        events = [(e["time"], e["event"]) for e in env.get_logs() if e.get("device_id") == "PM1"]
        self.assertEqual(events, [(45.17, "processing_started"), (245.17, "processing_completed"),
                                  (245.17, "fault"), (250, "recovery")])
        self.assertFalse(env.observe()["devices"]["PM1"]["is_faulted"])
        self.assertEqual(env.get_metrics()["processing_interruptions"], 0)
        wafer = env.get_wafer_history()["W01"]
        self.assertEqual(wafer["completed_stages"], 1)
        self.assertFalse(wafer["return_required"])
        self.assertEqual(wafer["residence_deadline_s"], 275.17)
