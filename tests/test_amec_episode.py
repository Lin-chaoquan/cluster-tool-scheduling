"""使用真实 DES 状态，替代 AMEC 的可选模型依赖。"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rl_adapter.training import TrainingEnv
from run_simulation import select_actions
from scenarios.amec_episode import training_episode
from visualization.policy import choose


SAMPLE = Path(__file__).parent / "fixtures/task1_two_pm_faults.json"


class EpisodeStub:
    def __init__(self, path, seed, *, adapter, start, limits, transform):
        self.a, self.seed, self.pending = adapter, seed, set()
        self.limits, self.transform = limits, transform
        self.o, self.info = start(adapter, seed)

    def collect(self, net, steps, mode, *, store):
        records = []
        for _ in range(steps):
            selected = select_actions(self.a, self.o, self.info, net)
            self.o, _, done, blocked, self.info = self.a.step(selected)
            if store:
                records.append(self.info["dt"])
            if done or blocked:
                break
        return records, self.a.env.get_metrics()


def prepare(ep):
    ep.prepared = True
    return ep


MODULES = {
    "AMEC.environment.episode": SimpleNamespace(Episode=EpisodeStub, Limits=SimpleNamespace),
    "AMEC.data.features": SimpleNamespace(ports=object()),
    "AMEC.model.recovery": SimpleNamespace(prepare=prepare),
}


class AMECEpisodeTests(unittest.TestCase):
    def test_transfer_and_segment_deltas(self):
        t = TrainingEnv()
        obs, info = t.reset(mode="expert", scenario=SAMPLE, policy=choose, start_time=95, seed=7)
        env = t.adapter.env
        cursor = env.get_log_size()
        with patch.dict(sys.modules, MODULES), patch.object(t.adapter, "reset", side_effect=AssertionError):
            ep = training_episode(t, obs, info, seed=42)
        self.assertIs(ep.a, t.adapter)
        self.assertEqual(env.get_log_size(), cursor)
        self.assertEqual((ep.o, ep.info), (obs, info))
        self.assertEqual((ep.seed, ep.info["seed"], ep.limits.max_seconds), (42, 7, 30000))
        self.assertTrue(ep.prepared)
        self.assertIs(ep.transform, MODULES["AMEC.data.features"].ports)
        self.assertEqual(ep.initial_metrics["processing_interruptions"], 1)
        self.assertEqual(ep.pending, {"TMA"})

        first, a = ep.collect(choose, 1)
        self.assertEqual(sum(first), a["elapsed_s"] - 95)
        self.assertEqual((a["delta_faults"], a["delta_processing_interruptions"]), (0, 0))
        rest, b = ep.collect(choose, 500, store=False)
        self.assertFalse(rest)
        self.assertTrue(b["all_successful"])
        self.assertEqual((b["delta_faults"], b["delta_processing_interruptions"]), (1, 1))
        self.assertEqual(b["processing_interruptions"], 2)
        self.assertEqual(a["delta_fault_returns"] + b["delta_fault_returns"], 2)
        self.assertEqual(ep.initial_metrics, t.initial_metrics)

    def test_pending_until_next_non_wait_and_stale_rejection(self):
        t = TrainingEnv()
        with self.assertRaises(RuntimeError):
            training_episode(t, {}, {})
        with patch.dict(sys.modules, MODULES):
            for tm, expected in ((35, {"TMA"}), (40, {"TMA"}), (45, set())):
                frame = t.reset(mode="expert", scenario=SAMPLE, policy=choose, start_time=tm)
                self.assertEqual(training_episode(t, *frame).pending, expected)
        obs, info = frame
        for stale in (dict(info, time=999), dict(info, candidates={}), dict(info, extra=True)):
            with self.assertRaises(ValueError):
                training_episode(t, obs, stale)
        t.step(select_actions(t.adapter, obs, info, choose))
        with self.assertRaises(ValueError):
            training_episode(t, obs, info)

    def test_missing_optional_module_and_same_time_event(self):
        t = TrainingEnv()
        frame = t.reset(scenario=SAMPLE)
        with patch.dict(sys.modules, {"AMEC.environment.episode": None}):
            with self.assertRaisesRegex(ImportError, "AMEC"):
                training_episode(t, *frame)
        t.adapter.env.set_fault("PM3", True)
        with self.assertRaises(ValueError):
            training_episode(t, *frame)
