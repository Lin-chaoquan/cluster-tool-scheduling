"""统一环境公开给调度适配器的只读查询。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from simulator.config import load_config
from tests.test_simulator import load_first_wafer_into_pm1, transfer_wafer


class PublicQueryTests(unittest.TestCase):
    def configured_env(self, *, reserve_target):
        config, *_ = load_config()
        rotation = config["TM"]["empty_rotation"]
        rotation.update(duration_s=2.5, reserve_target=reserve_target)
        rotation["initial_facing"]["TMA"] = "PM1"
        config["TBS"]["slots_s"]["IN"] = 42
        with TemporaryDirectory() as directory:
            path = Path(directory) / "devices.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            return ClusterToolEnv(config=path, check_invariants=True)

    def requirements(self, env, actor):
        return dict(zip(env.get_actions()[actor], env.get_action_requirements()[actor], strict=True))

    def test_batch_recipe_order_and_equipment_settings(self):
        env = ClusterToolEnv(recipes={name: [10] * 9 for name in ("B", "unused", "A")},
                             batch={"w1": ("A", 0), "w2": ("B", 200)})
        rules = env.get_rules()
        self.assertEqual(rules["recipe_ids"], ("B", "unused", "A"))
        self.assertEqual(rules["batch_recipe_ids"], ("B", "A"))
        env.step({"EFEM": ("LOAD", "A")}, next_decision_at=15)
        self.assertEqual(env.get_rules(), rules)
        env = self.configured_env(reserve_target=True)
        rules = env.get_rules()
        self.assertEqual(rules["TBS"]["slots_s"], {"IN": 42, "OUT": 2})
        self.assertEqual([rules["TM"][key] for key in ("pick_s", "rotate_s", "place_s")], [5, 10, 5])
        rules["TBS"]["slots_s"]["IN"] = -1
        self.assertEqual(env.get_rules()["TBS"]["slots_s"]["IN"], 42)

    def test_requirements_and_joint_check_have_no_side_effects(self):
        actions = {"EFEM": ("LOAD_LAST", "single"), "TMA": ("ROTATE", "LL-A")}
        for reserve in (True, False):
            with self.subTest(reserve=reserve):
                env = self.configured_env(reserve_target=reserve)
                before = env.observe(), env.get_logs()
                load = self.requirements(env, "EFEM")
                self.assertEqual(load[actions["EFEM"]], {"reserved_port": "LL-A", "duration_s": 15})
                self.assertEqual(load["WAIT", None], {"reserved_port": None, "duration_s": 0})
                rotation = self.requirements(env, "TMA")[actions["TMA"]]
                self.assertEqual(rotation, {"reserved_port": "LL-A" if reserve else None, "duration_s": 2.5})
                with self.assertRaises(ValueError):
                    env.validate_joint_action({"TMA": ("PICK", "LL-A")})
                if reserve:
                    with self.assertRaisesRegex(ValueError, "同时预约"):
                        env.validate_joint_action(actions)
                    with self.assertRaisesRegex(ValueError, "同时预约"):
                        env.step(actions)
                else:
                    self.assertIsNone(env.validate_joint_action(actions))
                self.assertEqual((env.observe(), env.get_logs()), before)

    def test_loaded_rotation_does_not_use_empty_rotation_settings(self):
        env = self.configured_env(reserve_target=True)
        env.step({"EFEM": ("LOAD_LAST", "single")}, next_decision_at=25)
        env.step({"TMA": ("ROTATE", "LL-A")})
        self.assertEqual(self.requirements(env, "TMA")["PICK", "LL-A"],
                         {"reserved_port": "LL-A", "duration_s": 5})
        env.step({"TMA": ("PICK", "LL-A")})
        self.assertEqual(self.requirements(env, "TMA")["ROTATE", "PM1"],
                         {"reserved_port": None, "duration_s": 10})
        env.step({"TMA": ("ROTATE", "PM1")})
        self.assertEqual(self.requirements(env, "TMA")["PLACE", "PM1"],
                         {"reserved_port": "PM1", "duration_s": 5})

    @staticmethod
    def endpoints(env):
        efem = env.observe()["devices"]["EFEM"]
        return efem["last_reached_port_id"], efem["target_port_id"]

    def test_load_endpoints_and_reset(self):
        env = ClusterToolEnv()
        self.assertEqual(self.endpoints(env), (None, None))
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=11)
        self.assertEqual(self.endpoints(env), ("FOUP", "LL-A"))
        self.assertEqual(env.get_action_requirements()["EFEM"], [])
        env.step({}, next_decision_at=12)
        self.assertEqual(self.endpoints(env), ("LL-A", "LL-A"))
        env.step({}, next_decision_at=15)
        self.assertEqual(self.endpoints(env), ("LL-A", None))
        env.reset()
        self.assertEqual(self.endpoints(env), (None, None))

    def test_exit_endpoints_follow_fault_return_and_disposal(self):
        for destination in ("FOUP", "ISOLATED"):
            with self.subTest(destination=destination):
                env = ClusterToolEnv(batch={"W1": ("single", 0)}, check_invariants=True)
                sim = env.simulator
                load_first_wafer_into_pm1(sim)
                if destination == "FOUP":
                    env.set_fault("PM1")
                else:
                    sim.advance_to(276)
                transfer_wafer(sim, "TMA", "PM1", "LL-B")
                sim.advance_to(sim.now + 10)
                self.assertEqual(self.requirements(env, "EFEM")["EXIT", None],
                                 {"reserved_port": "LL-B", "duration_s": 5})
                env.step({"EFEM": ("EXIT", None)}, next_decision_at=sim.now + 3)
                self.assertEqual(self.endpoints(env), ("LL-B", destination))
                env.step({}, next_decision_at=sim.now + 2)
                self.assertEqual(self.endpoints(env), (destination, None))

    def test_log_cursor_copies_only_new_events(self):
        env = ClusterToolEnv(batch={"W1": ("single", 0)})
        start = env.get_log_size()
        self.assertEqual(start, len(env.get_logs()))
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=15)
        new = env.get_logs(start)
        self.assertEqual(new, env.get_logs()[start:])
        self.assertEqual(env.get_logs(env.get_log_size()), [])
        switch = next(e for e in new if e["event"] == "switch")
        switch["occupied_slots"].clear()
        self.assertTrue(next(e for e in env.get_logs(start) if e["event"] == "switch")["occupied_slots"])
        for invalid in (-1, False, 1.5):
            with self.assertRaises(ValueError):
                env.get_logs(invalid)
