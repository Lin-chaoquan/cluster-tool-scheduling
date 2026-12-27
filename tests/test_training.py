"""训练接手测试使用仓库内小样本，无需本地大包或权重。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from rl_adapter.training import TrainingEnv
from run_simulation import select_actions
from scenarios.generate_starts import eligible_start
from simulator.config import DEFAULT_CONFIG
from visualization.policy import choose


SAMPLE = Path(__file__).parent / "fixtures/task1_pm_fault.json"


class TrainingTests(unittest.TestCase):
    def test_empty_and_failed_reset_preserve_scene(self):
        t = TrainingEnv()
        with self.assertRaises(RuntimeError):
            t.step({})
        obs, info = t.reset()
        self.assertEqual((info["time"], obs["W"]), (0, []))
        first = t.adapter
        for args in [dict(mode="other"), dict(start_time=0), dict(mode="expert", policy=choose),
                     dict(mode="expert", policy=choose, start_time=float("nan")),
                     dict(mode="random", scenario=SAMPLE), dict(scenario="stress_0001_control"),
                     dict(scenario="test_0000_control"),
                     dict(mode="expert", policy=choose, start_time=5000, scenario=SAMPLE)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                t.reset(**args)
            self.assertIs(first, t.adapter)
            self.assertEqual(obs, t.adapter.observe())

    def test_expert_mid_action_does_not_repeat_load_or_reward_history(self):
        t = TrainingEnv()
        obs, info = t.reset(mode="expert", scenario=SAMPLE, start_time=3.5,
                            policy="visualization.policy:choose")
        self.assertEqual(t.start_time_s, 3.5)
        self.assertFalse(info["candidates"]["EFEM"])
        self.assertEqual(set(info), {"time", "seed", "rules", "progress", "candidates", "action_mask"})
        self.assertEqual(info["candidates"], t.adapter.get_candidates())
        self.assertEqual(info["action_mask"], t.adapter.get_action_mask())
        self.assertEqual(obs, t.adapter.observe())
        self.assertTrue(t.adapter.auto_wait)
        joint = select_actions(t.adapter, obs, info, choose)
        _, _, done, blocked, after = t.step(joint)
        self.assertFalse(done or blocked)
        self.assertGreater(after["dt"], 0)
        self.assertEqual(after["dt"], after["time"] - 3.5)
        self.assertEqual(t.initial_metrics["elapsed_s"], 3.5)

    def test_expert_handoff_observes_only_occurred_pm_fault(self):
        nominal = json.loads(SAMPLE.read_text(encoding="utf-8"))
        nominal["faults"] = []
        a, b = TrainingEnv(), TrainingEnv()
        for when in (0, 45, 61.75, 62):
            args = dict(mode="expert", start_time=when, policy=choose)
            before = a.reset(**args, scenario=nominal)
            actual = b.reset(**args, scenario=SAMPLE)
            self.assertEqual(b.start_time_s, when)
            self.assertEqual(before == actual, when < 62)
            self.assertEqual(b.initial_metrics["processing_interruptions"], int(when == 62))
        obs, info = actual
        joint = select_actions(b.adapter, obs, info, choose)
        *_, after = b.step(joint)
        self.assertEqual(after["dt"], after["time"] - 62)
        self.assertEqual(b.adapter.env.get_metrics()["processing_interruptions"], 1)

    def test_live_random_only_draws_train_and_reproduces(self):
        case = json.loads(SAMPLE.read_text(encoding="utf-8"))
        case["batch"] = {f"W{i:02}": ["A", 0] for i in range(1, 21)}
        with patch("rl_adapter.training.DatasetCatalog") as catalog:
            catalog.return_value.train_ids.return_value = ("train_0001_control",)
            catalog.return_value.detail.return_value = dict(split="train", scenario=case,
                                                            config=DEFAULT_CONFIG)
            t = TrainingEnv(pm_faults=True, policies=(choose,))
            self.assertTrue(catalog.call_args.kwargs["pm_faults"])
            frame = t.reset(mode="random", seed=5)
            self.assertTrue(eligible_start(*frame))
            self.assertEqual(frame, t.reset(mode="random", seed=5))
            catalog.return_value.train_ids.assert_called_once_with()
            catalog.return_value.detail.assert_called_with("train_0001_control")
            for kw in [dict(scenario="validation_0000_control"), dict(scenario="test_0000_timing"),
                       dict(scenario=SAMPLE),
                       dict(mode="random", start_id="train_0001_05")]:
                with self.subTest(kw=kw), self.assertRaises(ValueError):
                    t.reset(**kw)
