"""取片保护只使用公开观测，不改动作掩码或仿真器。"""

import unittest
from copy import deepcopy

from evaluation.replay_pickup import keys_for, run, summary
from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from rl_adapter.schema import PM_IDS, RESOURCE_IDS
from run_simulation import run_episode, select_actions
from simulator.config import load_config
from tools.recovery_lab.pickup_guard import (
    _window,
    choose,
    choose_restart,
    forecast,
    protect,
)


def action(kind, source, destination, index, wafer=0):
    return dict(
        actuator="TMA",
        candidate_id=index,
        wafer_row=wafer,
        source=source,
        destination=destination,
        action_type=kind,
        command=(kind, source if kind == "PICK" else destination),
    )


def processing(seconds):
    return [0, 1, 0, 0, 0, 0, 1, seconds / 100]


class PickupTests(unittest.TestCase):
    def setUp(self):
        resources = {p: [1, 0, 0, 0, 0, 0, 1, 0] for p in PM_IDS}
        resources["TMA"] = [0, 0, 0, 1, 0]
        resources["PM1"] = processing(120)
        resources["PM5"] = processing(120)
        self.obs = dict(
            resources=resources,
            resource_ids=RESOURCE_IDS,
            time_scale_s=100,
            W=[[1, 0, 0]],
            W_extra=[dict(is_reentry=False, interrupted_pm=None, remaining_processing_s=None)],
            recipe_row=[0],
            P=[[0, 1, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0]],
        )
        self.wait = action("WAIT", None, None, 0, None)
        self.pick = action("PICK", "LL-A", "TMA", 1)

    def test_deadline_and_margin_are_different(self):
        for gap, slack in [(0, -5), (4, -1), (5, 0), (10, 5), (35, 25)]:
            window = _window({"PM1": 100}, "PM2", 20, 80 + gap)
            self.assertEqual(window["slack_s"], slack)
            self.assertEqual(window["risk"], gap < 10)
        self.assertEqual(_window({"PM1": 60, "PM2": 70}, "PM3", 20, 60)["slack_s"], -15)

    def test_defer_only_if_legal_and_no_alternative(self):
        rows = [self.wait, self.pick]
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True], 1), (0, "defer"))
        self.assertEqual(protect(self.obs, "TMA", rows, [False, True], 1), (1, None))
        self.obs["P"][0][2] = 1.5
        self.obs["P"][0][6] = 1
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True], 1), (1, None))
        self.obs["resources"]["PM3"][6] = 0
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True], 1), (0, "defer"))

    def test_held_wafer_never_waits_for_a_reroute(self):
        self.obs["resources"]["TMA"][4] = 1
        self.obs["P"][0][2] = 1.5
        self.obs["P"][0][6] = 1
        rows = [self.wait, action("ROTATE", "LL-A", "PM2", 1), action("ROTATE", "LL-A", "PM3", 2)]
        snapshot = deepcopy((self.obs, rows))
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True, True], 1), (2, "reroute"))
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True, False], 1), (1, None))
        self.assertEqual((self.obs, rows), snapshot)

    def test_resume_ignores_destination_full_duration_and_other_arm(self):
        self.obs["W_extra"][0].update(is_reentry=True, interrupted_pm=0, remaining_processing_s=20)
        self.obs["resources"]["PM5"] = processing(40)
        result = forecast(self.obs, self.pick)["PM2"]
        self.assertEqual(result["finish_in_s"], 40)
        self.assertEqual(result["min_gap_s"], 80)
        self.assertFalse(result["risk"])
        self.assertTrue(forecast(self.obs, self.pick, mode="restart")["PM2"]["risk"])
        self.obs["W"][0] = [0, 1, 0]
        self.assertFalse(forecast(self.obs, self.pick))
        with self.assertRaises(ValueError):
            forecast(self.obs, self.pick, mode="other")

    def test_fault_queue_looks_past_first_wafer(self):
        self.obs["resources"].update(PM1=processing(28), PM2=processing(42), PM3=[0, 0, 0, 0, 1, 0, 0, 0])
        rows = [self.wait, action("ROTATE", "PM1", "PM3", 1, None)]
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True], 1), (0, "priority"))
        self.obs["resources"]["PM2"] = processing(120)
        self.assertEqual(protect(self.obs, "TMA", rows, [True, True], 1), (1, None))

    def test_completed_wafer_and_healthy_capacity(self):
        self.obs["resources"]["PM1"] = [0, 0, 1, 0, 0, 0, 1, 0]
        wafer = [0] * 28
        wafer[3] = 1
        wafer[22] = 0.12
        self.obs["W"].append(wafer)
        self.obs["W"][0] += [0] * 25
        result = forecast(self.obs, self.pick)["PM2"]
        self.assertAlmostEqual(result["slack_s"], -23)
        self.obs["resources"]["PM2"][6] = 0
        self.assertFalse(forecast(self.obs, self.pick))


class PickupIntegrationTests(unittest.TestCase):
    def env(self, mode, faults):
        cfg = load_config()[0]
        cfg["PM"].update(processing_fault=mode, cleaning_fault="resume")
        case = dict(
            version=1,
            recipes={"A": [300, 315, 0, 0, 100, 0, 0, 0, 0]},
            batch={"W01": ["A", 0]},
            faults=faults,
        )
        return make_env(case, config=cfg, check_invariants=True)

    def test_different_pm_reentry_and_action_alignment(self):
        from tools.recovery_lab.pickup_features import COLUMNS, candidate_features

        for mode, policy, expected in (("restart", choose_restart, 315), ("resume", choose, 200)):
            env = self.env(mode, [["PM1", 145, 400]])
            adapter = RLAdapter(env)
            o, i = adapter.reset()
            caught = False
            for _ in range(300):
                ids, x = candidate_features(o, i)
                self.assertEqual(
                    ids,
                    tuple(
                        (a, r["candidate_id"]) for a in ("EFEM", "TMA", "TMB") for r in i["candidates"][a]
                    ),
                )
                for (actor, j), features in zip(ids, x, strict=True):
                    self.assertEqual(len(features), len(COLUMNS))
                    r = i["candidates"][actor][j]
                    if (
                        r["command"] == ("PLACE", "PM2")
                        and r["wafer_row"] is not None
                        and o["W_extra"][r["wafer_row"]]["is_reentry"]
                    ):
                        self.assertEqual(features[2], int(mode == "resume"))
                        self.assertAlmostEqual(features[3] * o["time_scale_s"], 5 + expected)
                        caught = True
                actions = select_actions(adapter, o, i, policy)
                o, _, done, blocked, i = adapter.step(actions)
                if done or blocked:
                    break
            self.assertTrue(caught)
            self.assertTrue(env.get_metrics()["all_successful"])
            self.assertIn(
                ("PM2", expected),
                [
                    (e["device_id"], e["duration_s"])
                    for e in env.get_logs()
                    if e["event"] == "processing_started"
                ],
            )

    def test_hidden_plan_does_not_change_prior_decisions(self):
        from tools.recovery_lab.pickup_features import candidate_features

        traces = []
        for faults in ([], [["PM1", 145, 400]]):
            a = RLAdapter(self.env("resume", faults))
            o, i = a.reset()
            trace = []
            while o["time_s"] < 145:
                action = select_actions(a, o, i, choose)
                trace.append((o["time_s"], candidate_features(o, i), action))
                o, _, done, blocked, i = a.step(action)
                if done or blocked:
                    break
            traces.append(trace)
        self.assertGreater(len(traces[0]), 3)
        self.assertEqual(*traces)

    def test_two_interruptions_with_remaining_time(self):
        env = self.env("resume", [["PM1", 145, 400], ["PM2", 325, 580]])
        metrics = run_episode(RLAdapter(env), choose)["metrics"]
        self.assertTrue(metrics["all_successful"])
        self.assertEqual(metrics["fault_returns"], 2)

    def test_feature_contract_rejects_changed_timing(self):
        from tools.recovery_lab.pickup_features import candidate_features

        obs, info = RLAdapter(self.env("resume", [])).reset()
        info["rules"]["TM"]["pick_s"] = 4
        with self.assertRaises(ValueError):
            candidate_features(obs, info)

    def test_isolation_and_pair_checks(self):
        for split in ("test", "stress"):
            with self.assertRaises(ValueError):
                keys_for(None, split)
            with self.assertRaises(ValueError):
                run((None, split + "_0000_control_pm", "GUARD"))
        a = dict(
            case="train_0000_control",
            rule="REF",
            processing_fault="resume",
            mode="fault",
            success=0,
            damaged_count=1,
            total=1,
            wph=0,
        )
        b = dict(a, rule="GUARD", success=1, damaged_count=0, wph=3)
        for rows in ([a], [a, b, a], [a, dict(b, total=2)], [a, dict(b, processing_fault="restart")]):
            with self.assertRaises(ValueError):
                summary(rows)
        result = summary([a, b])
        self.assertEqual(result["common"], 0)
        self.assertIsNone(result["GUARD"]["mean_wph"])
        self.assertEqual(result["GUARD"]["safe"], 1)
