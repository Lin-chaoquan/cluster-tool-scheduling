"""配置相对路径、故障规则和旧式单设备文件的兼容性。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from tests.single_path import demo_report
from simulator import ClusterToolSimulator
from simulator.config import DEFAULT_CONFIG, load_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.entry = self.base / "case.json"
        self.devices = self.base / "equipment" / "devices.json"
        self.devices.parent.mkdir()
        self.rules = self.base / "rules.json"
        self.models = self.read(DEFAULT_CONFIG.with_name("device_models.json"))
        self.settings = self.read(DEFAULT_CONFIG)
        self.settings.update(device_models="equipment/devices.json", fault_rules="rules.json")
        self.settings["default_batch"] = {"recipe": "test", "release_s": 2.5}
        self.route = {"recipe": "test", "pm_a": "PM3", "pm_b": "PM8"}
        self.models["example"]["recipes"]["test"] = [10] * 9
        self.write(self.devices, self.models)
        self.write(self.entry, self.settings)
        self.write(self.rules, {"PM": {"processing_fault": "resume",
                                       "cleaning_fault": "resume"}})

    @staticmethod
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_default_and_standalone_equivalent(self):
        self.assertNotIn("processing_fault", self.models["PM"])
        self.assertNotIn("cleaning_fault", self.models["PM"])
        self.assertEqual(load_config(), load_config(DEFAULT_CONFIG.with_name("device_models.json")))

    def test_invalid_asymmetric_ll_timing(self):
        for timing in ({"pump_down": 8}, {"LL-A": 10}, {"LL-A": 8, "LL-B": False},
                       {"pump_down": 8, "vent": 0}, {"pump_down": float("inf"), "vent": 10}):
            self.models["LL"]["switch_s"] = timing
            with self.subTest(timing=timing), self.assertRaises(ValueError):
                ClusterToolEnv(config=self.models)

    def test_relative_paths_and_default_batch(self):
        models, settings, device_path = load_config(str(self.entry))
        self.assertEqual(device_path, self.devices.resolve())
        self.assertNotIn("demo", settings)
        self.assertEqual(models["TM"]["empty_rotation"], self.models["TM"]["empty_rotation"])
        simulator = ClusterToolSimulator(self.entry)
        self.assertEqual(simulator.process_modules["PM1"].processing_fault_policy, "resume")
        self.assertEqual(simulator.process_modules["PM1"].cleaning_fault_policy, "resume")
        # 未投产的配方也须保留零行，保证配方索引与观测矩阵一致。
        self.assertEqual(simulator.get_entry_counts(), {"single": [0, 0, 0], "test": [25, 0, 0]})
        simulator.advance_to(2.5)
        self.assertEqual(simulator.get_entry_counts(), {"single": [0, 0, 0], "test": [25, 25, 0]})
        self.assertEqual(self.read(self.devices), self.models)

    def test_demo_route_uses_configured_chambers(self):
        env = ClusterToolEnv(config=self.entry, batch={"w": ("test", 2.5)})
        report = demo_report(env, demo=self.route)
        self.assertEqual(report["makespan_s"], 214.5)
        self.assertEqual([event["device_id"] for event in env.get_logs()
                          if event.get("state") == "PROCESSING"], ["PM3", "PM8"])

    def test_demo_route_follows_reversed_locks_and_renamed_buffers(self):
        self.models["EFEM"]["initial"].update(load_device="LL-B", unload_device="LL-A")
        self.models["TBS"]["stations"] = ["Y", "X"]
        self.models["TM"]["empty_rotation"]["initial_facing"]["TMB"] = "X.IN"
        self.write(self.devices, self.models)
        env = ClusterToolEnv(config=self.entry, batch={"W": ("test", 0)}, check_invariants=True)
        report = demo_report(env, demo=self.route)
        self.assertEqual(report["makespan_s"], 212)
        self.assertTrue(report["all_successful"])
        self.assertEqual([event["port_id"] for event in env.get_logs()
                          if event["event"] in ("transfer", "pick_completed", "place_completed")],
                         ["LL-B", "LL-B", "PM3", "PM3", "X.IN", "X.IN",
                          "PM8", "PM8", "Y.OUT", "Y.OUT", "LL-A", "LL-A"])
        self.assertEqual([(event["source_id"], event["destination_id"]) for event in env.get_logs()
                          if event["event"] in ("LOAD", "EXIT")], [("FOUP", "LL-B"), ("LL-A", "FOUP")])

    def test_reject_incompatible_demo_before_sending_commands(self):
        self.models["example"]["recipes"]["test"][2] = 0
        self.write(self.devices, self.models)
        env = ClusterToolEnv(config=self.entry, batch={"w": ("test", 0)})
        initial_log = env.get_logs()
        with self.assertRaisesRegex(ValueError, "PM3"):
            demo_report(env, demo=self.route)
        self.assertEqual(env.get_logs(), initial_log)

    def test_cannot_skip_remaining_wlc_in_combined_simulation(self):
        self.write(self.rules, {"PM": {"processing_fault": "restart",
                                       "cleaning_fault": "finish_on_recovery"}})
        with self.assertRaisesRegex(ValueError, "WLC"):
            ClusterToolEnv(config=self.entry)

    def test_legacy_copy_uses_builtin_rules_and_inline_override(self):
        self.models["PM"]["processing_fault"] = "resume"
        self.write(self.devices, self.models)
        models, settings, device_path = load_config(self.devices)
        self.assertEqual(device_path, self.devices.resolve())
        self.assertEqual(settings["default_batch"]["recipe"], "single")
        self.assertEqual(models["PM"]["processing_fault"], "resume")
        self.assertEqual(models["PM"]["cleaning_fault"], "resume")
        self.assertEqual(load_config()[0]["PM"]["processing_fault"], "restart")

    def test_invalid_simulation_or_fault_settings(self):
        for group, key, value in [("default_batch", "release_s", True),
                                  ("default_batch", "release_s", -1),
                                  ("default_batch", "recipe", "")]:
            data = self.read(self.entry)
            data[group][key] = value
            self.write(self.entry, data)
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                load_config(self.entry)
            self.write(self.entry, self.settings)
        self.write(self.rules, {"PM": {"processing_fault": "resume"}})
        with self.assertRaisesRegex(ValueError, "cleaning_fault"):
            load_config(self.entry)

    def test_optional_extensions_stay_disabled(self):
        env = ClusterToolEnv(config=self.entry, batch={"W": ("test", 0)})
        rules = env.get_rules()["LL"]
        self.assertEqual((rules["mode"], rules["capacity"]), ("dedicated", 2))
        self.assertEqual(rules["slot_directions"]["LL-A"], {"LL-A.1": "IN", "LL-A.2": "IN"})
        self.assertEqual(rules["slot_directions"]["LL-B"], {"LL-B.1": "OUT", "LL-B.2": "OUT"})
        self.assertEqual(set(env.get_actions()), {"EFEM", "TMA", "TMB"})
        before = env.observe()
        for name in ("LL-A", "TBS-A", "TBS-A.IN"):
            with self.assertRaises(ValueError):
                env.set_fault(name)
            with self.assertRaises(ValueError):
                env.step({name: ("PUMP", None)})
        self.assertEqual(before, env.observe())
        self.models["LL"]["mode"] = "mixed"
        self.write(self.devices, self.models)
        with self.assertRaisesRegex(ValueError, "LL.mode"):
            load_config(self.entry)

    def test_invalid_capacity_and_ambiguous_residence_key_are_rejected(self):
        for device, key in (("LL", "capacity"), ("PM", "capacity"), ("TBS", "capacity_per_slot")):
            with self.subTest(device=device):
                models = self.read(DEFAULT_CONFIG.with_name("device_models.json"))
                models[device][key] = 1 if device == "LL" else 2
                self.write(self.devices, models)
                with self.assertRaisesRegex(ValueError, key):
                    load_config(self.entry)
        self.models["PM"]["wlc_s"] = self.models["PM"].pop("residence_limit_s")
        self.write(self.devices, self.models)
        with self.assertRaisesRegex(ValueError, "residence_limit_s"):
            load_config(self.entry)

    def test_duplicate_wafer_ids_do_not_silently_reduce_batch_size(self):
        self.models["FOUP"]["initial"]["wafer_ids"] = ["W", "W"]
        self.write(self.devices, self.models)
        with self.assertRaisesRegex(ValueError, "编号不能重复"):
            ClusterToolSimulator(self.entry)

    def test_default_ids_require_a_nonempty_list(self):
        initial = self.models["FOUP"]["initial"]
        for invalid in ("W01", {"W01": 0}, None, 1, []):
            with self.subTest(invalid=invalid):
                initial["wafer_ids"] = invalid
                self.write(self.devices, self.models)
                with self.assertRaisesRegex(ValueError, r"FOUP\.initial\.wafer_ids"):
                    load_config(self.entry)
                with self.assertRaisesRegex(ValueError, r"FOUP\.initial\.wafer_ids"):
                    ClusterToolSimulator(self.devices)
        del initial["wafer_ids"]
        self.write(self.devices, self.models)
        with self.assertRaisesRegex(ValueError, r"FOUP\.initial\.wafer_ids"):
            load_config(self.devices)

    def test_default_ids_reject_invalid_entries_before_deduplication(self):
        for invalid in ("", " \t", 1, False, None, ["W02"], {"id": "W02"}, "W01"):
            with self.subTest(invalid=invalid):
                self.models["FOUP"]["initial"]["wafer_ids"] = ["W01", invalid]
                self.write(self.devices, self.models)
                with self.assertRaisesRegex(ValueError, r"FOUP\.initial\.wafer_ids\[1\]"):
                    load_config(self.entry)

    def test_explicit_batch_ids_must_be_nonempty_strings(self):
        for invalid in ("", " \t", 1, None, ("W02",)):
            batch = {"W01": ("test", 0), invalid: ("test", 0)}
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, r"batch\[1\]"):
                ClusterToolSimulator(self.entry, batch=batch)

    def test_default_and_explicit_ids_keep_input_order(self):
        self.models["FOUP"]["initial"]["wafer_ids"] = ["W20", "W01"]
        self.write(self.devices, self.models)
        for batch, expected in [(None, ["W20", "W01"]),
                                ({"B": ("test", 0), "A": ("test", 0)}, ["B", "A"])]:
            with self.subTest(batch=batch):
                sim = ClusterToolSimulator(self.entry, batch=batch)
                self.assertEqual(list(sim.wafers), expected)
                self.assertEqual(list(sim.foup.resident_wafers), expected)
                sim.advance_to(2.5)
                loaded = sim.execute_action("EFEM", "LOAD", "test")
                self.assertEqual(loaded.wafer_id, expected[0])
