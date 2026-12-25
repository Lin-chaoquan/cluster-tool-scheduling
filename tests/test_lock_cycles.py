"""双槽锁腔的自动切压、逐片交接与预约。所有指令均通过统一环境下达。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from simulator.config import load_config


def make_env(count, **options):
    batch = {f"W{i}": ("single", 0) for i in range(1, count + 1)}
    return ClusterToolEnv(batch=batch, check_invariants=True, **options)


class LockCycleTests(unittest.TestCase):
    def advance(self, env, until, **commands):
        obs, _, _, blocked, info = env.step(commands, next_decision_at=until)
        self.assertFalse(blocked)
        self.assertEqual(info["time"], until)
        return obs["devices"]

    def assert_reservations(self, env, slots):
        sim = env.simulator
        self.assertEqual(sim.transfers.reserved_slots, slots)
        self.assertEqual(sim.get_snapshot()["reserved_slots"], slots)

    def test_two_loads_and_two_picks_share_one_pressure_cycle(self):
        env = make_env(2)
        self.advance(env, 5, EFEM=("LOAD", "single"))
        self.assert_reservations(env, {"LL-A": "LL-A.1"})
        lock = self.advance(env, 15)["LL-A"]
        self.assertEqual((lock["state"], lock["current_wafer_id"]), ("ATMOSPHERIC", "W1"))
        self.assertIsNone(env.get_wafer_history()["W1"]["ready_for_pickup_at_s"])
        self.assertNotIn(("PICK", "LL-A"), env.get_actions()["TMA"])
        self.advance(env, 20, EFEM=("LOAD", "single"))
        self.assert_reservations(env, {"LL-A": "LL-A.2"})
        lock = self.advance(env, 30)["LL-A"]
        self.assertEqual((lock["state"], lock["wafer_count"]), ("PUMPING_DOWN", 2))
        self.assert_reservations(env, {})
        self.advance(env, 40)
        self.assertEqual([w["ready_for_pickup_at_s"] for w in env.get_wafer_history().values()], [40, 40])
        lock = self.advance(env, 42.5, TMA=("PICK", "LL-A"))["LL-A"]
        self.assert_reservations(env, {"LL-A": "LL-A.1"})
        self.assertEqual(lock["wafer_count"], 2)
        devices = self.advance(env, 45)
        self.assertEqual(devices["TMA"]["held_wafer_id"], "W1")
        self.assertEqual(devices["LL-A"]["state"], "VACUUM")
        self.assertEqual(devices["LL-A"]["current_slot_id"], "LL-A.2")
        self.assertEqual(env.get_wafer_history()["W2"]["ready_for_pickup_at_s"], 40)
        self.advance(env, 55, TMA=("ROTATE", "PM1"))
        self.advance(env, 60, TMA=("PLACE", "PM1"))
        self.advance(env, 70, TMA=("ROTATE", "LL-A"))
        devices = self.advance(env, 75, TMA=("PICK", "LL-A"))
        self.assertEqual(devices["TMA"]["held_wafer_id"], "W2")
        self.assertEqual(devices["LL-A"]["state"], "VENTING")
        self.assertEqual(self.advance(env, 85)["LL-A"]["state"], "ATMOSPHERIC")

    def test_final_wafer_or_explicit_last_starts_pump_down_with_one_wafer(self):
        for count, action in [(1, "LOAD"), (2, "LOAD_LAST")]:
            with self.subTest(count=count, action=action):
                env = make_env(count)
                lock = self.advance(env, 15, EFEM=(action, "single"))["LL-A"]
                self.assertEqual((lock["wafer_count"], lock["state"]), (1, "PUMPING_DOWN"))
                self.advance(env, 25)
                self.assertIn(("PICK", "LL-A"), env.get_actions()["TMA"])
                self.assertNotIn(("LOAD", "single"), env.get_actions()["EFEM"])

    def test_refill_keeps_the_older_wafer_in_its_slot_and_first_in_line(self):
        env = make_env(3)
        self.assertNotIn(("LOAD_REFILL", "single"), env.get_actions()["EFEM"])
        self.advance(env, 15, EFEM=("LOAD", "single"))
        self.advance(env, 40, EFEM=("LOAD_REFILL", "single"))
        lock = self.advance(env, 45, TMA=("PICK", "LL-A"))["LL-A"]
        self.assertEqual((lock["state"], lock["current_slot_id"]), ("VENTING", "LL-A.2"))
        self.assertIsNone(env.get_wafer_history()["W2"]["ready_for_pickup_at_s"])
        self.assertNotIn(("LOAD", "single"), env.get_actions()["EFEM"])
        self.advance(env, 55, TMA=("ROTATE", "PM1"))
        self.advance(env, 60, EFEM=("LOAD", "single"), TMA=("PLACE", "PM1"))
        self.assert_reservations(env, {"LL-A": "LL-A.1"})
        lock = self.advance(env, 80, TMA=("ROTATE", "LL-A"))["LL-A"]
        self.assertEqual(lock["slots"]["LL-A.1"]["current_wafer_id"], "W3")
        self.assertEqual(lock["slots"]["LL-A.2"]["current_wafer_id"], "W2")
        self.assertEqual(lock["current_wafer_id"], "W2")
        self.assertEqual(env.get_wafer_history()["W2"]["ready_for_pickup_at_s"], 80)
        devices = self.advance(env, 85, TMA=("PICK", "LL-A"))
        self.assertEqual(devices["TMA"]["held_wafer_id"], "W2")
        self.assertEqual(devices["LL-A"]["current_wafer_id"], "W3")
        self.assertEqual(devices["LL-A"]["state"], "VACUUM")

    def test_joint_reservation_conflict_rejects_entire_load(self):
        config, *_ = load_config()
        rotation = config["TM"]["empty_rotation"]
        rotation["initial_facing"]["TMA"] = "PM1"
        rotation["reserve_target"] = True
        with TemporaryDirectory() as folder:
            path = Path(folder) / "devices.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            env = make_env(3, config=path)
            for action in ("LOAD_LAST", "LOAD_REFILL"):
                if action == "LOAD_REFILL":
                    self.advance(env, 15, EFEM=("LOAD", "single"))
                commands = {"EFEM": (action, "single"), "TMA": ("ROTATE", "LL-A")}
                for name, command in commands.items():
                    self.assertIn(command, env.get_actions()[name])
                before = env.observe(), env.get_logs()
                with self.assertRaises(ValueError):
                    env.step(commands)
                self.assertEqual((env.observe(), env.get_logs()), before)
                self.assert_reservations(env, {})

    def send_to_unload_lock(self, env, start, action="PLACE", *, load_next=False):
        """从已对准 LL-A、TBS-A.IN 开始，经 PM1 和 PM5 加工，652 秒后放入 LL-B。"""
        for offset, commands in [
            (5, {"TMA": ("PICK", "LL-A")}),
            (15, {"TMA": ("ROTATE", "PM1")}),
            (220, {"TMA": ("PLACE", "PM1")}),
            (225, {"TMA": ("PICK", "PM1")}),
            (235, {"TMA": ("ROTATE", "TBS-A.IN")}),
            (290, {"TMA": ("PLACE", "TBS-A.IN")}),
            (295, {"TMB": ("PICK", "TBS-A.IN"), "TMA": ("ROTATE", "TBS-B.OUT")}),
            (305, {"TMB": ("ROTATE", "PM5")}),
            (610, {"TMB": ("PLACE", "PM5")}),
            (615, {"TMB": ("PICK", "PM5")}),
            (625, {"TMB": ("ROTATE", "TBS-B.OUT")}),
            (632, {"TMB": ("PLACE", "TBS-B.OUT")}),
            (637, {"TMA": ("PICK", "TBS-B.OUT")}),
            (647, {"TMA": ("ROTATE", "LL-B")}),
        ]:
            if load_next and offset == 225:
                commands["EFEM"] = ("LOAD", "single")
            self.advance(env, start + offset, **commands)
        return self.advance(env, start + 652, TMA=(action, "LL-B"))["LL-B"]

    def test_unload_waits_for_two_then_returns_one_at_a_time(self):
        env = make_env(2)
        self.advance(env, 15, EFEM=("LOAD", "single"))
        self.advance(env, 40, EFEM=("LOAD", "single"))
        lock = self.send_to_unload_lock(env, 40)
        self.assertEqual((lock["state"], lock["wafer_count"]), ("VACUUM", 1))
        self.assertNotIn(("EXIT", None), env.get_actions()["EFEM"])
        self.advance(env, 702, TMA=("ROTATE", "LL-A"), TMB=("ROTATE", "TBS-A.IN"))
        lock = self.send_to_unload_lock(env, 702)
        self.assertEqual((lock["state"], lock["wafer_count"]), ("VENTING", 2))
        self.advance(env, 1364)
        devices = self.advance(env, 1366, EFEM=("EXIT", None))
        self.assert_reservations(env, {"LL-B": "LL-B.1"})
        self.assertEqual(devices["EFEM"]["current_wafer_id"], "W1")
        self.assertEqual(devices["LL-B"]["current_wafer_id"], "W2")
        self.assertEqual(self.advance(env, 1369)["LL-B"]["state"], "ATMOSPHERIC")
        self.advance(env, 1370, EFEM=("EXIT", None))
        self.assert_reservations(env, {"LL-B": "LL-B.2"})
        self.assertEqual(self.advance(env, 1374)["LL-B"]["state"], "PUMPING_DOWN")
        self.assertEqual([w["returned_at_s"] for w in env.get_wafer_history().values()], [1369, 1374])
        self.assertEqual(env.get_metrics()["makespan_s"], 1374)

    def test_place_last_releases_single_wafer_and_supports_concurrent_exit_and_pick(self):
        env = make_env(2)
        self.advance(env, 15, EFEM=("LOAD", "single"))
        self.advance(env, 40, EFEM=("LOAD", "single"))
        lock = self.send_to_unload_lock(env, 40, "PLACE_LAST")
        self.assertEqual((lock["state"], lock["wafer_count"]), ("VENTING", 1))
        self.advance(env, 702, TMA=("ROTATE", "LL-A"))
        self.advance(env, 703, TMA=("PICK", "LL-A"), EFEM=("EXIT", None))
        self.assert_reservations(env, {"LL-A": "LL-A.2", "LL-B": "LL-B.1"})
        devices = self.advance(env, 707)
        self.assertEqual(devices["LL-A"]["state"], "VENTING")
        self.assertEqual(devices["LL-B"]["state"], "PUMPING_DOWN")
        self.assertEqual(devices["TMA"]["held_wafer_id"], "W2")
        self.assertEqual(env.get_wafer_history()["W1"]["returned_at_s"], 707)
        self.assert_reservations(env, {})

    def test_exit_last_pumps_down_with_one_wafer_then_refills_vacant_slot(self):
        env = make_env(3)
        self.advance(env, 15, EFEM=("LOAD", "single"))
        self.advance(env, 40, EFEM=("LOAD", "single"))
        self.send_to_unload_lock(env, 40)
        self.advance(env, 702, TMA=("ROTATE", "LL-A"), TMB=("ROTATE", "TBS-A.IN"))
        self.send_to_unload_lock(env, 702, load_next=True)
        self.advance(env, 1364)
        lock = self.advance(env, 1369, EFEM=("EXIT_LAST", None))["LL-B"]
        self.assertEqual((lock["state"], lock["current_wafer_id"]), ("PUMPING_DOWN", "W2"))
        self.assertIsNone(env.get_wafer_history()["W2"]["ready_for_pickup_at_s"])
        self.advance(env, 1379, TMA=("ROTATE", "LL-A"), TMB=("ROTATE", "TBS-A.IN"))
        lock = self.send_to_unload_lock(env, 1379)
        self.assertEqual(lock["slots"]["LL-B.1"]["current_wafer_id"], "W3")
        self.assertEqual(lock["current_slot_id"], "LL-B.2")
        self.advance(env, 2041)
        self.advance(env, 2046, EFEM=("EXIT", None))
        self.advance(env, 2051, EFEM=("EXIT", None))
        self.assertEqual([w["returned_at_s"] for w in env.get_wafer_history().values()], [1369, 2046, 2051])
