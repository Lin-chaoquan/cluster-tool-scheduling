"""空手换向、提前转向、预约和持片旋转使用各自的时序和约束。"""
import json
import tempfile
import unittest
from pathlib import Path

import simpy

from environment import ClusterToolEnv
from simulator import ClusterToolSimulator
from simulator.config import DEFAULT_CONFIG
from simulator.devices import TM


class RotationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "devices.json"
        self.config = json.loads(DEFAULT_CONFIG.with_name("device_models.json").read_text(encoding="utf-8"))
        self.rule = self.config["TM"]["empty_rotation"]
        self.rule.update(allow_preposition=True, reserve_target=False, duration_s=2.5,
                         initial_facing={"TMA": "PM1", "TMB": "TBS-A.IN"})

    def write_config(self):
        self.path.write_text(json.dumps(self.config), encoding="utf-8")
        return self.path

    def test_required_settings(self):
        """缺配置、字符串布尔值、错误时长和不可达朝向不能被当成默认配置。"""
        config = self.config["TM"]
        clock = simpy.Environment()
        reachable_port_ids = config["reach"]["TMA"]
        with self.assertRaisesRegex(ValueError, "empty_rotation"):
            missing_config = {key: value for key, value in config.items() if key != "empty_rotation"}
            TM(clock, "TMA", reachable_port_ids, missing_config)
        for key, value in [
            ("allow_preposition", "false"), ("reserve_target", 0),
            ("duration_s", True), ("duration_s", 0), ("duration_s", float("nan")),
            ("initial_facing", {"TMA": "PM8"}), ("status", "unknown"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                invalid_config = {**config, "empty_rotation": {**self.rule, key: value}}
                TM(clock, "TMA", reachable_port_ids, invalid_config)

    def test_only_pick_ports_and_no_early_pick(self):
        simulator = ClusterToolSimulator(self.write_config())
        robot_a = simulator.transfer_modules["TMA"]
        robot_b = simulator.transfer_modules["TMB"]
        self.assertEqual((robot_a.facing_port_id, robot_b.facing_port_id), ("PM1", "TBS-A.IN"))
        self.assertEqual(robot_a.empty_rotation_rules, {**self.rule, "initial_facing": "PM1"})
        self.assertIn(("ROTATE", "TBS-B.OUT"), simulator.get_available_actions("TMA"))
        self.assertNotIn(("ROTATE", "TBS-B.IN"), simulator.get_available_actions("TMA"))
        self.assertNotIn(("ROTATE", "LL-B"), simulator.get_available_actions("TMA"))
        self.assertNotIn(("ROTATE", "TBS-B.OUT"), simulator.get_available_actions("TMB"))
        self.assertNotIn(("ROTATE", robot_b.facing_port_id), simulator.get_available_actions("TMB"))
        simulator.execute_action("TMA", "ROTATE", "LL-A")
        self.assertTrue(robot_a.is_empty_rotation)
        self.assertFalse(robot_a.is_holding_wafer)
        self.assertNotIn("LL-A", simulator.reserved_port_ids)
        simulator.advance_to(2.5)
        self.assertEqual(robot_a.facing_port_id, "LL-A")
        self.assertFalse(robot_a.is_empty_rotation)
        with self.assertRaises(ValueError):
            simulator.execute_action("TMA", "PICK", "LL-A")

    def test_preposition_disabled_still_requires_alignment(self):
        self.rule["allow_preposition"] = False
        simulator = ClusterToolSimulator(self.write_config())
        simulator.execute_action("EFEM", "LOAD_LAST", "single")
        simulator.advance_to(15)
        self.assertNotIn(("ROTATE", "LL-A"), simulator.get_available_actions("TMA"))
        simulator.advance_to(25)
        self.assertIn(("ROTATE", "LL-A"), simulator.get_available_actions("TMA"))
        with self.assertRaises(ValueError):
            simulator.execute_action("TMA", "PICK", "LL-A")
        simulator.execute_action("TMA", "ROTATE", "LL-A")
        simulator.advance_to(27.5)
        simulator.execute_action("TMA", "PICK", "LL-A")
        simulator.advance_to(32.5)
        simulator.execute_action("TMA", "ROTATE", "PM1")
        self.assertFalse(simulator.transfer_modules["TMA"].is_empty_rotation)
        self.assertEqual(simulator.transfer_modules["TMA"].scheduled_end_at_s, 42.5)

    def test_reservation_only_during_rotation(self):
        self.rule["reserve_target"] = True
        simulator = ClusterToolSimulator(self.write_config())
        simulator.execute_action("TMA", "ROTATE", "LL-A")
        self.assertIn("LL-A", simulator.reserved_port_ids)
        self.assertNotIn(("LOAD", "single"), simulator.get_available_actions("EFEM"))
        simulator.advance_to(2.5)
        self.assertNotIn("LL-A", simulator.reserved_port_ids)
        self.assertIn(("LOAD", "single"), simulator.get_available_actions("EFEM"))

    def test_parallel_load_checks_reservation_before_mutating(self):
        actions = {"EFEM": ("LOAD", "single"), "TMA": ("ROTATE", "LL-A")}
        self.rule["reserve_target"] = True
        env = ClusterToolEnv(config=self.write_config())
        before = env.observe()
        with self.assertRaises(ValueError):
            env.step(actions)
        self.assertEqual(env.observe(), before)

        self.rule["reserve_target"] = False
        env = ClusterToolEnv(config=self.write_config())
        env.step(actions)
        self.assertEqual(env.simulator.now, 2.5)
        self.assertEqual(env.simulator.transfer_modules["TMA"].facing_port_id, "LL-A")
        self.assertIn("LL-A", env.simulator.reserved_port_ids)  # EFEM 仍在进片
