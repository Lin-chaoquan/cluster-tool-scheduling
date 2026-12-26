"""核对独立工作台与命令行的仿真结果。"""
from copy import deepcopy
import unittest

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from visualization.__main__ import Dashboard
from visualization.policy import choose
from visualization.session import Session


def single_wafer():
    return dict(version=1, recipes={"A": [200] * 4 + [300] * 5}, batch={"W1": ["A", 0]})


class SessionTests(unittest.TestCase):
    def test_dashboard_configuration_is_local_and_reversible(self):
        case = single_wafer()
        dashboard = Dashboard(lambda: Session(case))
        first = dashboard.request({"op": "open"})
        second = dashboard.request({"op": "open"})
        self.assertNotEqual(first["session"], second["session"])

        def request(op, **values):
            return dashboard.request(dict(op=op, session=first["session"], **values))

        # 加工中改工时会新建批次，旧日志游标不得截掉新批次的首条记录。
        before = request("play", seconds=70)
        cursor = len(before["logs"])
        self.assertEqual(request("read", cursor=cursor)["logs"], [])
        changed = request("configure", pm="PM1", times={"A": 123.5}, cursor=cursor)
        self.assertEqual(changed["time"], 0)
        self.assertTrue(changed["modified"])
        self.assertEqual(changed["logs"], first["logs"])
        pm = request("play", seconds=70)["devices"]["PM1"]
        self.assertEqual(pm["processing_duration_s"], 123.5)
        self.assertEqual(pm["scheduled_end_at_s"], pm["state_started_at_s"] + 123.5)
        request("fault", pm="PM1", failed=True)
        other = dashboard.request(dict(op="read", session=second["session"]))
        self.assertEqual(other["time"], 0)
        self.assertEqual(other["manual"], [])
        self.assertEqual(other["recipes"], single_wafer()["recipes"])
        self.assertEqual(case, single_wafer())
        reset = request("reset")
        self.assertEqual(reset["manual"], [])
        self.assertEqual(reset["recipes"]["A"][0], 123.5)
        restored = request("restore")
        self.assertFalse(restored["modified"])
        self.assertEqual(restored["recipes"], single_wafer()["recipes"])
        self.assertEqual(restored["rules"], first["rules"])

    def test_invalid_requests_leave_live_batch_intact(self):
        case = single_wafer()
        case["recipes"]["B"] = [0, 120, 120, 120] + [150] * 5
        dashboard = Dashboard(lambda: Session(case))
        key = dashboard.request({"op": "open"})["session"]
        dashboard.request(dict(op="play", session=key, seconds=70))
        before = deepcopy(dashboard.request(dict(op="fault", session=key, pm="PM2", failed=True)))
        invalid = [
            dict(op="configure", pm="PM1", times={"A": 55, "B": 80}),
            dict(op="configure", pm="PM2", times={"A": 55, "B": -1}),
            dict(op="configure", pm="PM2", times={"A": float("nan")}),
            dict(op="fault", pm="TMA", failed=True),
            dict(op="fault", pm="PM2", failed=0),
            dict(op="step", cursor=len(before["logs"]) + 1),
            dict(op="play", seconds=False),
            dict(op="play", seconds=None),
            dict(op="unknown"),
        ]
        for body in invalid:
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    dashboard.request(dict(body, session=key))
                self.assertEqual(dashboard.request(dict(op="read", session=key)), before)

    def test_manual_interruption_recovers_through_foup(self):
        session = Session(single_wafer())
        session.advance(70, limit=64)
        pm = session.frame()["devices"]["PM1"]
        self.assertEqual(pm["state"], "PROCESSING")
        session.fault("PM1", True)
        failed = session.frame()
        self.assertEqual(failed["manual"], ["PM1"])
        self.assertTrue(failed["devices"]["PM1"]["is_faulted"])
        self.assertTrue(failed["wafers"]["W1"]["return_required"])
        self.assertEqual(failed["wafers"]["W1"]["remaining_processing_s"], pm["remaining_time_s"])
        session.fault("PM1", False)
        self.assertFalse(session.frame()["devices"]["PM1"]["is_faulted"])
        session.advance(limit=100)
        result = session.frame()["metrics"]
        self.assertEqual(result["processing_interruptions"], 1)
        self.assertEqual(result["fault_returns"], 1)
        self.assertTrue(result["all_successful"])

    def test_frames_hide_future_fault_and_recovery(self):
        def scenario(end):
            return Session(dict(single_wafer(), faults=[["PM1", 84.7, end]]))

        plain, early, late = Session(single_wafer()), scenario(100.3), scenario(200.3)
        for session in (plain, early, late):
            session.advance(84.6, limit=64)
        self.assertEqual(plain.frame(), early.frame())
        for session in (early, late):
            session.advance()
        self.assertEqual(early.frame()["time"], 84.7)
        self.assertTrue(early.frame()["devices"]["PM1"]["is_faulted"])
        self.assertEqual(early.frame(), late.frame())
        early.fault("PM1", True)
        early.advance(20, limit=64)
        self.assertTrue(early.frame()["devices"]["PM1"]["is_faulted"])
        early.fault("PM1", False)
        self.assertFalse(early.frame()["devices"]["PM1"]["is_faulted"])

    def test_demo_warmup_and_fast_forward_match_benchmark(self):
        dashboard = Dashboard(Session, start=980)
        frame = dashboard.request({"op": "open"})
        key = frame["session"]
        self.assertEqual(frame["time"], 980)
        self.assertIsNone(frame["metrics"]["makespan_s"])
        for _ in range(100):
            if frame["status"] != "ready":
                break
            frame = dashboard.request(dict(op="fast", session=key))
        expected = run_episode(RLAdapter(make_env()), choose)
        self.assertEqual(frame["status"], "finished")
        self.assertEqual(frame["metrics"], expected["metrics"])

    def test_fractional_playback_matches_event_steps(self):
        case = dict(single_wafer(), faults=[["PM1", 84.7, 100.3]])
        direct, playback = Session(case), Session(case)
        direct.advance(limit=100)
        for _ in range(400):
            if playback.status != "ready":
                break
            playback.advance(3.3, limit=64)
        self.assertEqual(playback.status, "finished")
        self.assertEqual(playback.frame(), direct.frame())
