"""验证自动切压、单片、多片、不同配方及故障情形下的组合设备。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment.observation import observe
from simulator import ClusterToolSimulator
from simulator.config import DEFAULT_CONFIG
from simulator.devices import BaseDevice, BufferSlot, EFEM, FOUP, LL, PM, PMState, TBS, TM
from simulator.wafer import Wafer


def transfer_wafer(simulator, robot_id, source_id, destination_id):
    """从已对准的源端口开始，依次取片、旋转、放片，每步推进到该动作结束。"""
    robot = simulator.transfer_modules[robot_id]
    for action, port_id in [("PICK", source_id), ("ROTATE", destination_id), ("PLACE", destination_id)]:
        simulator.execute_action(robot_id, action, port_id)
        simulator.advance_to(robot.scheduled_end_at_s)


def load_first_wafer_into_pm1(simulator):
    """启动进片并切压，45 秒时晶圆进入 PM1。"""
    action = "LOAD_LAST" if simulator.auto_cycle and simulator.foup.waiting_count > 1 else "LOAD"
    simulator.execute_action("EFEM", action, "single")
    simulator.advance_to(15)
    if not simulator.auto_cycle:
        simulator.switch_load_lock("LL-A")
    simulator.advance_to(25)
    transfer_wafer(simulator, "TMA", "LL-A", "PM1")


class SimulatorTests(unittest.TestCase):
    def test_devices_share_one_simpy_environment(self):
        simulator = ClusterToolSimulator(batch={"W": ("single", 0)})
        for expected_type, device in [
            (FOUP, simulator.foup),
            (EFEM, simulator.efem),
            (LL, simulator.load_locks["LL-A"]),
            (TM, simulator.transfer_modules["TMA"]),
            (PM, simulator.process_modules["PM1"]),
            (BufferSlot, simulator.ports["TBS-A.IN"]),
        ]:
            with self.subTest(device_id=device.device_id):
                self.assertIsInstance(device, expected_type)
                self.assertIsInstance(device, BaseDevice)
                self.assertIs(device.env, simulator.env)
        station = simulator.buffer_stations["TBS-A"]
        self.assertIsInstance(station, TBS)
        self.assertIs(station.slots["IN"], simulator.ports["TBS-A.IN"])
        self.assertIsInstance(simulator.wafers["W"], Wafer)

    def test_batch_and_physical_inventory_are_read_only_views(self):
        simulator = ClusterToolSimulator(batch={"W": ("single", 0)})
        wafer = simulator.wafers["W"]
        self.assertIs(simulator.foup.resident_wafers["W"], wafer)
        for mapping in (simulator.wafers, simulator.foup.resident_wafers):
            with self.assertRaises(TypeError):
                mapping["W"] = Wafer("W", "single")
        self.assertIs(simulator.wafers["W"], wafer)
        self.assertIs(simulator.foup.resident_wafers["W"], wafer)

    def test_single_wafer_route(self):
        simulator = ClusterToolSimulator(batch={"a": ("single", 0)})
        wafer = simulator.wafers["a"]
        load_first_wafer_into_pm1(simulator)
        self.assertEqual(simulator.now, 45)
        self.assertIs(simulator.process_modules["PM1"].current_wafer, wafer)
        self.assertTrue(simulator.foup.is_empty)
        simulator.advance_to(245)
        transfer_wafer(simulator, "TMA", "PM1", "TBS-B.IN")
        simulator.execute_action("TMB", "ROTATE", "TBS-B.IN")
        simulator.execute_action("TMA", "ROTATE", "TBS-A.OUT")
        self.assertEqual(simulator.process_modules["PM1"].scheduled_end_at_s, 300)
        simulator.advance_to(315)
        transfer_wafer(simulator, "TMB", "TBS-B.IN", "PM6")
        simulator.advance_to(635)
        transfer_wafer(simulator, "TMB", "PM6", "TBS-A.OUT")
        simulator.advance_to(657)
        transfer_wafer(simulator, "TMA", "TBS-A.OUT", "LL-B")
        unload_lock = simulator.load_locks["LL-B"]
        self.assertIs(unload_lock.current_wafer, wafer)
        self.assertFalse(simulator.efem.can_unload())
        self.assertEqual(unload_lock.state.value, "VENTING")
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 687)
        self.assertTrue(simulator.efem.can_unload())
        self.assertEqual(wafer.location_id, "LL-B")
        simulator.execute_action("EFEM", "EXIT")
        # 退片启动即腾空 LL-B，交接结束才释放预约并计入盒内库存。
        self.assertIsNone(unload_lock.current_wafer)
        self.assertIs(simulator.efem.current_wafer, wafer)
        self.assertEqual(wafer.location_id, "EFEM")
        self.assertEqual(len(observe(simulator)["W"]), 1)
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 690)
        self.assertEqual(simulator.foup.finished_count, 0)
        self.assertNotIn("a", simulator.foup.resident_wafers)
        self.assertIn("LL-B", simulator.reserved_port_ids)
        self.assertIs(simulator.efem.current_wafer, wafer)
        self.assertEqual(simulator.efem.remaining_time_s, 2)
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 692)
        self.assertIsNone(simulator.efem.current_wafer)
        self.assertNotIn("LL-B", simulator.reserved_port_ids)
        self.assertIs(simulator.foup.resident_wafers["a"], wafer)
        self.assertIs(simulator.wafers["a"], wafer)
        self.assertEqual(wafer.location_id, "FOUP")
        self.assertTrue(wafer.is_returned)
        observation = observe(simulator)
        self.assertEqual(observation["W"], [])
        self.assertEqual(observation["F"]["single"], [0, 0, 1])
        self.assertEqual(observation["G"], [1, 1, 692])
        self.assertTrue(simulator.is_finished())

    def test_residence_deadline_includes_pick_duration(self):
        for delay_s in (25, 26):
            with self.subTest(delay_s=delay_s):
                simulator = ClusterToolSimulator()
                load_first_wafer_into_pm1(simulator)
                simulator.advance_to(245 + delay_s)
                simulator.execute_action("TMA", "PICK", "PM1")
                simulator.advance_to(250 + delay_s - 0.5)
                self.assertEqual(observe(simulator)["W"][0][22:25], [0, 25.5 - delay_s, 1])
                simulator.advance_to_next_event()
                self.assertEqual(simulator.recorder.residence_log[0][2], delay_s - 25)
                self.assertEqual(observe(simulator)["W"][0][23:25], [0, 0])

    def test_resume_interrupted_processing_and_cleaning(self):
        config = json.loads(DEFAULT_CONFIG.with_name("device_models.json").read_text(encoding="utf-8"))
        config["PM"]["processing_fault"] = "resume"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "devices.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            simulator = ClusterToolSimulator(path, batch={"a": ("single", 0)})
        load_first_wafer_into_pm1(simulator)
        simulator.advance_to(100)
        simulator.set_device_fault("PM1", True)
        simulator.advance_to(120)
        self.assertEqual(observe(simulator)["resources"]["PM1"], [7, 0, 0])
        self.assertEqual(observe(simulator)["reentry"]["a"]["remaining_processing_s"], 145)
        simulator.set_device_fault("PM1", False)
        simulator.advance_to(265)
        self.assertIs(simulator.process_modules["PM1"].state, PMState.AWAITING_RETURN)
        simulator.execute_action("TMA", "PICK", "PM1")
        simulator.advance_to_next_event()
        simulator.advance_to(280)
        simulator.set_device_fault("PM1", True)
        simulator.advance_to(310)
        self.assertEqual(observe(simulator)["resources"]["PM1"], [5, 0, 40])
        simulator.set_device_fault("PM1", False)
        simulator.advance_to(350)
        self.assertIs(simulator.process_modules["PM1"].state, PMState.IDLE)

    def test_release_and_load(self):
        simulator = ClusterToolSimulator(batch={"x": ("single", 4)})
        self.assertEqual(simulator.get_available_actions("EFEM"), [("WAIT", None)])
        simulator.advance_to_next_event()
        simulator.execute_action("EFEM", "LOAD", "single")
        self.assertEqual(simulator.get_available_actions("EFEM"), [])
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 10)  # 空 LL-B 完成首次抽真空
        simulator.advance_to_next_event()
        observation = observe(simulator)
        self.assertEqual(observation["resources"]["EFEM"], [2, 1, 3])
        self.assertEqual(len(observation["resources"]), 18)
        self.assertEqual(len(observation["W"][0]), 29)
        self.assertEqual(observation["F"]["single"], [0, 0, 0])
        simulator.advance_to_next_event()
        self.assertFalse(simulator.efem.can_load())
        self.assertEqual(observe(simulator)["resources"]["LL-A"], [0, 1, 10, 1])

    def test_both_robots_pick_at_same_time(self):
        simulator = ClusterToolSimulator()
        load_first_wafer_into_pm1(simulator)
        simulator.execute_action("TMA", "ROTATE", "LL-A")
        simulator.advance_to(55)
        simulator.execute_action("EFEM", "LOAD_LAST", "single")
        simulator.advance_to(70)
        simulator.advance_to(80)
        transfer_wafer(simulator, "TMA", "LL-A", "PM2")
        simulator.execute_action("TMA", "ROTATE", "PM1")
        simulator.advance_to(245)
        transfer_wafer(simulator, "TMA", "PM1", "TBS-A.IN")
        simulator.execute_action("TMA", "ROTATE", "PM2")
        simulator.advance_to(315)
        simulator.execute_action("TMA", "PICK", "PM2")
        simulator.execute_action("TMB", "PICK", "TBS-A.IN")
        simulator.advance_to_next_event()
        self.assertTrue(all(robot.is_holding_wafer for robot in simulator.transfer_modules.values()))
        self.assertEqual(len(observe(simulator)["W"]), 2)
        self.assertEqual(simulator.foup.wip_count, 2)

    def test_recipe_compatibility_and_failed_place(self):
        simulator = ClusterToolSimulator(
            recipes={"a": [10, 0, 0, 0, 0, 20, 0, 0, 0], "b": [0, 2, 0, 0, 4, 0, 0, 0, 0]},
            batch={"1": ("a", 0), "2": ("b", 5)},
        )
        simulator.execute_action("EFEM", "LOAD_LAST", "a")
        simulator.advance_to(15)
        simulator.advance_to(25)
        simulator.execute_action("TMA", "PICK", "LL-A")
        simulator.advance_to_next_event()
        self.assertNotIn(("ROTATE", "PM2"), simulator.get_available_actions("TMA"))
        simulator.execute_action("TMA", "ROTATE", "PM1")
        simulator.advance_to_next_event()
        simulator.execute_action("TMA", "PLACE", "PM1")
        simulator.set_device_fault("PM1", True)
        simulator.advance_to_next_event()
        self.assertTrue(simulator.transfer_modules["TMA"].is_holding_wafer)
        self.assertNotIn(("PLACE", "PM1"), simulator.get_available_actions("TMA"))
        self.assertEqual(observe(simulator)["F"]["b"], [1, 1, 0])
