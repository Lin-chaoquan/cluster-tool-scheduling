"""任务一的静态可达、工艺路径与实时交接条件。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from environment.observation import encode_wafer
from simulator import ClusterToolSimulator
from simulator.config import load_config
from simulator.constraints import can_transfer_after_rotation, is_destination
from simulator.topology import PM_GROUPS, PM_INDEX, STAGE_INDICES, ToolTopology


class TopologyTests(unittest.TestCase):
    def configured_env(self, config, **options):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "devices.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return ClusterToolEnv(config=path, batch={"W": ("single", 0)}, check_invariants=True, **options)

    def test_port_order_and_direction(self):
        config, *_ = load_config()
        config["TM"]["reach"]["TMA"].reverse()
        config["TBS"]["stations"] = ["X", "Y"]
        topology = ToolTopology.from_config(config)
        self.assertEqual(topology.reach["TMA"], (
            "PM4", "PM3", "PM2", "PM1", "LL-B", "LL-A", "X.IN", "X.OUT", "Y.IN", "Y.OUT",
        ))
        self.assertEqual(topology.pick_ports["TMA"] - topology.place_ports["TMA"],
                         {"LL-A", "X.OUT", "Y.OUT"})
        self.assertEqual(topology.place_ports["TMA"] - topology.pick_ports["TMA"],
                         {"LL-B", "X.IN", "Y.IN"})
        self.assertEqual(topology.pick_ports["TMB"] - topology.place_ports["TMB"], {"X.IN", "Y.IN"})
        self.assertEqual(topology.place_ports["TMB"] - topology.pick_ports["TMB"], {"X.OUT", "Y.OUT"})
        self.assertEqual(topology.pick_ports["TMB"] & topology.place_ports["TMB"],
                         {"PM5", "PM6", "PM7", "PM8", "PM9"})
        with self.assertRaises(TypeError):
            topology.reach["TMA"] = ()

    def test_observation_positions_are_stable_when_configuration_order_changes(self):
        config, *_ = load_config()
        config["LL"]["initial"] = {"LL-B": "ATM", "LL-A": "ATM"}
        config["TBS"]["stations"].reverse()
        config["TBS"]["slots_s"] = {"OUT": 2, "IN": 50}
        reach = config["TM"]["reach"]
        config["TM"]["reach"] = {"TMB": reach["TMB"], "TMA": reach["TMA"][::-1]}
        env = self.configured_env(config)
        topology = env.simulator.topology
        expected = (
            "FOUP", "EFEM", "TMA", "TMB", "LL-A", "LL-B",
            "TBS-A.IN", "TBS-A.OUT", "TBS-B.IN", "TBS-B.OUT",
            "PM1", "PM2", "PM3", "PM4", "PM5", "PM6", "PM7", "PM8", "PM9",
        )
        self.assertEqual(topology.positions, expected)
        self.assertEqual(env.simulator.positions, expected)
        self.assertEqual(topology.inbound_slots, ("TBS-A.IN", "TBS-B.IN"))
        self.assertEqual(topology.outbound_slots, ("TBS-A.OUT", "TBS-B.OUT"))
        self.assertEqual(topology.reach["TMA"][-4:], ("TBS-B.OUT", "TBS-B.IN", "TBS-A.OUT", "TBS-A.IN"))
        self.assertEqual(env.get_actions()["TMA"][1], ("ROTATE", "PM4"))
        obs, *_ = env.step({"EFEM": ("LOAD", "single")}, next_decision_at=15)
        self.assertEqual(tuple(obs["resources"]), expected[1:])
        self.assertEqual(obs["W"][0][3:22], [0] * 4 + [1] + [0] * 14)

    def test_recipe_columns_match_stage_groups_and_observation(self):
        simulator = ClusterToolSimulator()
        self.assertEqual(STAGE_INDICES, ((0, 1, 2, 3), (4, 5, 6, 7, 8)))
        for stage, group in enumerate(PM_GROUPS, start=1):
            for pm_id in group:
                self.assertEqual(simulator.topology.pm_stage[pm_id], stage)
                self.assertEqual(simulator.process_modules[pm_id].recipe_time_index, PM_INDEX[pm_id])
        wafer = simulator.wafers["W01"].get_snapshot()
        features = encode_wafer(wafer, 0, simulator.positions, (12, 0, 0, 7, 1, 8, 0, 0, 4))
        self.assertEqual(features[-4:], [7, 2, 1, 3])

    def test_efem_connections_define_lock_roles_through_fault_return(self):
        config, *_ = load_config()
        config["EFEM"]["initial"].update(load_device="LL-B", unload_device="LL-A")
        env = self.configured_env(config, faults=[("PM1", 50, 60)])
        topology = env.simulator.topology
        self.assertEqual((topology.load_port_id, topology.unload_port_id), ("LL-B", "LL-A"))
        self.assertEqual(topology.pick_ports["TMA"] & {"LL-A", "LL-B"}, {"LL-B"})
        self.assertEqual(topology.place_ports["TMA"] & {"LL-A", "LL-B"}, {"LL-A"})
        obs, *_ = env.step({"EFEM": ("LOAD", "single"), "TMA": ("ROTATE", "LL-B")}, next_decision_at=1)
        self.assertEqual(obs["reserved"], ["LL-B"])
        self.assertEqual(obs["devices"]["LL-A"]["state"], "PUMPING_DOWN")
        for time_s, actions in [
            (25, {}),
            (30, {"TMA": ("PICK", "LL-B")}),
            (40, {"TMA": ("ROTATE", "PM1")}),
            (50, {"TMA": ("PLACE", "PM1")}),
            (60, {}),
            (65, {"TMA": ("PICK", "PM1")}),
            (75, {"TMA": ("ROTATE", "LL-A")}),
            (90, {"TMA": ("PLACE", "LL-A")}),
            (95, {"EFEM": ("EXIT", None)}),
        ]:
            *_, info = env.step(actions, next_decision_at=time_s)
            self.assertEqual(info["time"], time_s)
        self.assertEqual(env.get_wafer_history()["W"]["last_return_to_foup_at_s"], 95)
        self.assertIn(("RELOAD", "W"), env.get_actions()["EFEM"])
        _, _, done, *_ = env.step({}, next_decision_at=115)
        self.assertFalse(done)
        self.assertEqual(env.get_metrics()["completed"], 0)

    def test_efem_requires_two_distinct_valid_locks(self):
        for load, unload in [("LL-A", "LL-A"), ("LL-B", "LL-B"), ("PM1", "LL-B"), ("LL-A", None)]:
            config, *_ = load_config()
            config["EFEM"]["initial"].update(load_device=load, unload_device=unload)
            with self.subTest(load=load, unload=unload), self.assertRaisesRegex(ValueError, "EFEM.initial"):
                ToolTopology.from_config(config)

    def test_reject_invalid_connections(self):
        for section, key, value in [
            ("TM", "reach", {"TMA": ["LL-A"]}),
            ("LL", "initial", {"LL-A": "ATM", "LL-C": "ATM"}),
            ("TBS", "stations", ["TBS-A", "TBS-A"]),
            ("TBS", "slots_s", {"OUT": 2}),
        ]:
            config, *_ = load_config()
            config[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaisesRegex(ValueError, key):
                ToolTopology.from_config(config)
        for wrong_port in ("PM1", "PM5", "PM10"):
            config, *_ = load_config()
            config["TM"]["reach"]["TMA"][-1] = wrong_port
            with self.subTest(port=wrong_port), self.assertRaisesRegex(ValueError, "TM.reach.TMA"):
                ToolTopology.from_config(config)


class ActionConstraintTests(unittest.TestCase):
    def test_only_ready_source_makes_empty_rotation_productive(self):
        simulator = ClusterToolSimulator(auto_cycle=True)
        simulator.execute_action("TMA", "ROTATE", "PM1")
        simulator.execute_action("EFEM", "LOAD_LAST", "single")
        simulator.advance_to(15)
        self.assertIn(("ROTATE", "LL-A"), simulator.get_available_actions("TMA"))
        self.assertFalse(can_transfer_after_rotation(simulator, "TMA", "LL-A"))
        simulator.advance_to(25)
        before = simulator.get_snapshot()
        self.assertTrue(can_transfer_after_rotation(simulator, "TMA", "LL-A"))
        self.assertFalse(can_transfer_after_rotation(simulator, "TMA", "LL-B"))
        self.assertFalse(can_transfer_after_rotation(simulator, "TMB", "LL-A"))
        self.assertEqual(simulator.get_snapshot(), before)
        simulator.execute_action("TMA", "ROTATE", "LL-A")
        simulator.advance_to(35)
        self.assertIn(("PICK", "LL-A"), simulator.get_available_actions("TMA"))

    def test_recipe_stage_and_fault_are_independent(self):
        simulator = ClusterToolSimulator(
            recipes={"a": [25, 0, 40, 0, 0, 20, 0, 0, 0]}, batch={"W": ("a", 0)}, auto_cycle=True,
        )
        simulator.execute_action("EFEM", "LOAD", "a")
        simulator.advance_to(25)
        simulator.execute_action("TMA", "PICK", "LL-A")
        simulator.advance_to(30)
        simulator.set_device_fault("PM1")
        self.assertTrue(is_destination(simulator, "TMA", "PM1"))
        self.assertFalse(is_destination(simulator, "TMA", "PM2"))  # 工时为零
        self.assertFalse(is_destination(simulator, "TMA", "PM6"))  # 尚未完成第一阶段
        self.assertFalse(can_transfer_after_rotation(simulator, "TMA", "PM1"))
        self.assertTrue(can_transfer_after_rotation(simulator, "TMA", "PM3"))
        self.assertEqual(set(simulator.get_available_actions("TMA")),
                         {("WAIT", None), ("ROTATE", "PM1"), ("ROTATE", "PM3")})
        simulator.execute_action("TMA", "ROTATE", "PM1")
        self.assertNotIn("PM1", simulator.reserved_port_ids)
        simulator.advance_to(40)
        with self.assertRaises(ValueError):
            simulator.execute_action("TMA", "PLACE", "PM1")
        simulator.set_device_fault("PM1", False)
        simulator.execute_action("TMA", "PLACE", "PM1")
        self.assertIn("PM1", simulator.reserved_port_ids)
        simulator.advance_to(70)
        simulator.execute_action("TMA", "PICK", "PM1")
        simulator.advance_to(75)
        self.assertEqual(set(simulator.get_available_actions("TMA")),
                         {("WAIT", None), ("ROTATE", "TBS-A.IN"), ("ROTATE", "TBS-B.IN")})

    def test_early_rotation_does_not_authorize_place_into_busy_module(self):
        simulator = ClusterToolSimulator(auto_cycle=True)
        simulator.execute_action("EFEM", "LOAD_LAST", "single")
        simulator.advance_to(25)
        simulator.execute_action("TMA", "PICK", "LL-A")
        simulator.advance_to(30)
        simulator.execute_action("TMA", "ROTATE", "PM1")
        simulator.advance_to(40)
        simulator.execute_action("TMA", "PLACE", "PM1")
        simulator.advance_to(45)
        simulator.execute_action("TMA", "ROTATE", "LL-A")
        simulator.execute_action("EFEM", "LOAD_LAST", "single")
        simulator.advance_to(70)
        simulator.execute_action("TMA", "PICK", "LL-A")
        simulator.advance_to(75)
        self.assertFalse(can_transfer_after_rotation(simulator, "TMA", "PM1"))
        simulator.execute_action("TMA", "ROTATE", "PM1")
        simulator.advance_to(85)
        self.assertNotIn(("PLACE", "PM1"), simulator.get_available_actions("TMA"))
        self.assertIs(simulator.process_modules["PM1"].current_wafer, simulator.wafers["W01"])
        self.assertIs(simulator.transfer_modules["TMA"].held_wafer, simulator.wafers["W02"])
