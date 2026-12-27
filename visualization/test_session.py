"""核对独立工作台与命令行的仿真结果。"""
from copy import deepcopy
import unittest
from unittest.mock import Mock

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from visualization.__main__ import Dashboard
from visualization.policy import choose
from visualization.session import Session


def single_wafer():
    return dict(version=1, recipes={"A": [200] * 4 + [300] * 5}, batch={"W1": ["A", 0]})


class SessionTests(unittest.TestCase):
    def test_parallel_rule_worked_example(self):
        demo = Session(wafer_count=50)
        demo.advance(305, limit=1000)
        obs = demo.obs
        for name, seconds in (("PM3", 20), ("PM4", 60), ("LL-A", 0)):
            index = 2 if name == "LL-A" else 7
            self.assertAlmostEqual(obs["resources"][name][index] * obs["time_scale_s"], seconds)
        demo.advance(limit=10000)
        frame = demo.frame()
        events = [(e["time"], e["actuator_id"], e["event"], e["target"]) for e in frame["logs"]
                  if "actuator_id" in e and e["time"] in (305, 325, 395)]
        self.assertIn((305, "TMA", "ROTATE", "PM3"), events)
        self.assertIn((325, "TMA", "PICK", "PM3"), events)
        self.assertIn((395, "TMA", "PICK", "LL-A"), events)
        self.assertIn((395, "TMB", "PICK", "TBS-A.IN"), events)
        self.assertTrue(frame["metrics"]["all_successful"])
        self.assertEqual(frame["metrics"]["residence_violation_count"], 0)
        self.assertEqual(frame["metrics"]["makespan_s"], 8160)
        self.assertEqual(round(frame["metrics"]["wph"], 2), 22.06)

    def test_limits_are_per_batch_and_gap_requires_complete_good_batch(self):
        session = Session()
        baseline = session.frame()["limits"]
        self.assertEqual((baseline["lower_s"], baseline["feasible_s"]), (2537, 2880))
        self.assertIsNone(baseline["gap"])
        session.advance(limit=10000)
        result = session.frame()
        self.assertTrue(result["metrics"]["all_successful"])
        self.assertAlmostEqual(result["limits"]["gap"], result["metrics"]["makespan_s"] / 2537 - 1)
        session.configure("PM1", {"single": 400})
        self.assertIsNone(session.frame()["limits"]["feasible_s"])
        self.assertIsNone(session.frame()["limits"]["gap"])
        session.configure("PM1", {"single": 5})
        self.assertFalse(session.frame()["limits"]["available"])
        session.reset(session.original)
        self.assertEqual(session.frame()["limits"], baseline)

    def test_fault_observed_between_reads_invalidates_gap_until_reset(self):
        session = Session(dict(single_wafer(), faults=[["PM4", 12, 22]]))
        self.assertFalse(session.frame()["limits"]["observed_fault"])
        session.advance(limit=100)
        result = session.frame()
        self.assertTrue(result["metrics"]["all_successful"])
        self.assertTrue(result["limits"]["observed_fault"])
        self.assertIsNone(result["limits"]["gap"])
        self.assertTrue(session.frame(len(session.logs))["limits"]["observed_fault"])
        session.reset()
        self.assertFalse(session.frame()["limits"]["observed_fault"])

    def test_catalog_preview_and_new_simulation_do_not_alter_live_session(self):
        catalog = Mock()
        catalog.summary.return_value = dict(available=True, rows=[dict(id="train_0000_control")])
        catalog.detail.return_value = dict(id="train_0000_control", scenario=single_wafer(),
                                           config="configs/device_models.json")
        dashboard = Dashboard(Session, start=80, catalog=catalog, seed=17)
        live = dashboard.request(dict(op="open"))
        self.assertEqual(dashboard.request(dict(op="dataset")), catalog.summary.return_value)
        case = dashboard.request(dict(op="sample", id="train_0000_control"))
        self.assertEqual(case["scenario"], single_wafer())
        fresh = dashboard.request(dict(op="open", sample=case["id"], config="ignored.json"))
        self.assertEqual((fresh["time"], fresh["seed"], fresh["metrics"]["total"]), (0, 17, 1))
        self.assertEqual(fresh["label"], case["id"])
        self.assertNotEqual(fresh["session"], live["session"])
        self.assertEqual(dashboard.request(dict(op="read", session=live["session"]))["time"], 80)

    def test_custom_sessions_have_own_inventory_time_and_limits(self):
        board = Dashboard(Session, start=80, seed=11)
        live = board.request(dict(op="open"))
        custom = board.request(dict(op="open", wafer_count=50))
        self.assertEqual((custom["time"], custom["seed"], custom["wafer_count"]), (0, 11, 50))
        self.assertEqual((custom["metrics"]["total"], len(custom["wafers"])), (50, 50))
        self.assertEqual(custom["limits"]["feasible_s"], 5130)
        key = custom["session"]
        board.request(dict(op="step", session=key))
        restored = board.request(dict(op="reset", session=key))
        self.assertEqual(restored["wafers"], custom["wafers"])
        old = board.request(dict(op="read", session=live["session"]))
        self.assertEqual((old["time"], old["metrics"]["total"]), (80, 25))
        for fields in (dict(wafer_count=51), dict(wafer_count=True), dict(wafer_count=None),
                       dict(wafer_count=2, pm=True), dict(wafer_count=1, sample="train_0000_control")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                board.request(dict(op="open", **fields))

    def test_paired_pm_preview_and_frames_expose_only_observed_events(self):
        sample = dict(id="train_0000_control", scenario=dict(single_wafer(), faults=[]),
                      config="configs/device_models.json")
        catalog, pm_catalog = Mock(), Mock()
        catalog.summary.return_value = dict(available=True, rows=[dict(id=sample["id"])])
        catalog.detail.return_value = sample
        dashboard = Dashboard(Session, catalog=catalog, pm_catalog=pm_catalog)
        self.assertEqual(dashboard.request(dict(op="dataset")),
                         dict(available=True, pm_available=True, rows=[dict(id=sample["id"])]))
        self.assertEqual(dashboard.request(dict(op="sample", id=sample["id"], pm=True)), sample)
        pm_catalog.detail.assert_not_called()

        # 同一生产输入分别无故障、90 秒停机后早恢复及晚恢复。仅会话编号应不同。
        initial, sessions = [], []
        for end in (None, 190, 390):
            if end is not None:
                case = dict(single_wafer(), faults=[["PM1", 90, end]])
                pm_catalog.detail.return_value = dict(sample, scenario=case)
            frame = dashboard.request(dict(op="open", sample=sample["id"], pm=end is not None))
            sessions.append(frame.pop("session"))
            initial.append(frame)
        self.assertEqual(initial[0], initial[1])
        self.assertEqual(initial[0], initial[2])

        def advance(seconds):
            return [dashboard.request(dict(op="play", session=key, seconds=seconds)) for key in sessions]

        plain, early, late = advance(89)
        self.assertEqual(plain["devices"]["PM1"]["state"], "PROCESSING")
        self.assertEqual(plain, early)
        self.assertEqual(plain, late)
        plain, early, late = advance(1)
        self.assertEqual(early, late)
        self.assertEqual(early["time"], 90)
        self.assertFalse(plain["limits"]["observed_fault"])
        self.assertTrue(early["limits"]["observed_fault"])
        self.assertEqual(early["metrics"]["processing_interruptions"], 1)
        self.assertTrue(early["wafers"]["W1"]["return_required"])
        self.assertEqual(early["devices"]["PM1"]["state"], "AWAITING_RETURN")
        self.assertTrue(any(e["event"] == "fault" and e["time"] == 90 for e in early["logs"]))
        _, early, late = advance(100)
        self.assertFalse(early["devices"]["PM1"]["is_faulted"])
        self.assertTrue(late["devices"]["PM1"]["is_faulted"])

    def test_second_pm_fault_hidden_until_it_occurs(self):
        case = dict(single_wafer(), faults=[])
        sample = dict(id="test_0000_control", scenario=case, sha256="1" * 64,
                      config="configs/device_models.json")
        catalog, pm_catalog = Mock(), Mock()
        catalog.detail.return_value = sample
        dashboard = Dashboard(Session, catalog=catalog, pm_catalog=pm_catalog)
        runs = []
        for second in ([], [["PM2", 120, 220]]):
            paired = dict(case, faults=[["PM1", 90, 190], *second])
            pm_catalog.detail.return_value = dict(sample, scenario=paired, original_sha256=sample["sha256"])
            initial = dashboard.request(dict(op="open", sample=sample["id"], pm=True))
            key = initial.pop("session")
            before = dashboard.request(dict(op="play", session=key, seconds=119))
            at_hit = dashboard.request(dict(op="play", session=key, seconds=1))
            runs.append((initial, before, at_hit))
        self.assertEqual(runs[0][:2], runs[1][:2])
        self.assertTrue(runs[1][1]["devices"]["PM1"]["is_faulted"])
        self.assertFalse(runs[0][2]["devices"]["PM2"]["is_faulted"])
        self.assertTrue(runs[1][2]["devices"]["PM2"]["is_faulted"])

    def test_paired_pm_rejects_missing_or_mismatched_inputs(self):
        case = dict(version=1, recipes={"A": [100] * 9, "B": [150] * 9},
                    batch={"W01": ["A", 0], "W02": ["B", 0]}, faults=[])
        sample = dict(id="train_0000_control", scenario=case, config="configs/device_models.json", sha256="1" * 64)
        catalog, pm_catalog = Mock(), Mock()
        catalog.detail.return_value = sample
        request = dict(op="open", sample=sample["id"], pm=True)
        with self.assertRaisesRegex(ValueError, "未安装"):
            Dashboard(Session, catalog=catalog).request(request)
        dashboard = Dashboard(Session, catalog=catalog, pm_catalog=pm_catalog)
        paired = dict(case, faults=[["PM1", 90, 190]])
        for change in (
            dict(config="configs/simulation.json"),
            dict(original_sha256="2" * 64),
            dict(scenario=dict(paired, recipes=dict(case["recipes"], B=[155] * 9))),
            dict(scenario=dict(paired, recipes=dict(reversed(case["recipes"].items())))),
            dict(scenario=dict(paired, batch=dict(reversed(case["batch"].items())))),
        ):
            with self.subTest(change=change):
                pm_catalog.detail.return_value = {**sample, "scenario": paired, **change}
                with self.assertRaisesRegex(ValueError, "不匹配"):
                    dashboard.request(request)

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
