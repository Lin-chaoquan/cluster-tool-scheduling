import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.benchmark import main as benchmark
from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import main, run_episode
from simulator.config import load_config
from visualization.policy import choose

CASE = Path(__file__).parent / "fixtures" / "task1_mixed.json"
PM_CASE = CASE.with_name("task1_pm_fault.json")


class EvaluationTests(unittest.TestCase):
    def test_resume_audit_uses_validation_only(self):
        from unittest.mock import patch

        from evaluation.replay_v2_modes import replay

        case = dict(
            version=1,
            recipes={"A": [300, 0, 0, 0, 100, 0, 0, 0, 0]},
            batch={"W01": ["A", 0]},
            faults=[["PM1", 315, 615]],
        )
        device = load_config()[0]
        device["PM"].update(processing_fault="restart", cleaning_fault="resume")
        resume = dict(device, PM=dict(device["PM"], processing_fault="resume"))
        with patch("evaluation.replay_v2_modes._dataset") as factory:
            factory.return_value.detail.side_effect = [
                dict(scenario=case, config=d) for d in (device, resume, device, device)
            ]
            job = ("old", "new", "validation_0000_control_pm")
            pair = replay(job)
            self.assertEqual([r["elapsed_s"] for r in pair], [1250, 980])
            self.assertEqual(device["PM"]["processing_fault"], "restart")
            with self.assertRaisesRegex(ValueError, "双版本输入不一致"):
                replay(job)

    def test_custom_size_and_pinned_batches(self):
        self.assertEqual(make_env(wafer_count=25).reset(), make_env().reset())
        for n, capacity in ((1, 25), (25, 25), (26, 50), (50, 50)):
            with self.subTest(n=n):
                env = make_env(wafer_count=n)
                self.assertEqual(env.get_metrics()["total"], n)
                self.assertEqual(env.simulator.foup.capacity, capacity)
                self.assertEqual(list(env.get_wafer_history()), [f"W{i:02}" for i in range(1, n + 1)])
                self.assertEqual(env.reset(), make_env(wafer_count=n).reset())
        for invalid in (False, "2", 2.0, 0, 51):
            with self.assertRaises(ValueError):
                make_env(wafer_count=invalid)
        self.assertEqual(make_env(CASE, wafer_count=2).reset(), make_env(CASE).reset())
        with self.assertRaisesRegex(ValueError, "实际片数"):
            make_env(CASE, wafer_count=3)

    def test_explicit_settings_keep_capacity_release_and_original_inventory(self):
        devices = load_config()[0]
        with self.assertRaisesRegex(ValueError, "容量"):
            make_env(config=devices, wafer_count=26)
        make_env(config=devices, wafer_count=3)
        self.assertEqual(len(devices["FOUP"]["initial"]["wafer_ids"]), 25)
        with TemporaryDirectory() as tmp:
            settings = Path(tmp) / "custom.json"
            settings.write_text(json.dumps(dict(
                device_models=str(Path("configs/device_models.json").resolve()),
                fault_rules=str(Path("configs/fault_rules.json").resolve()),
                default_batch=dict(recipe="single", release_s=18))))
            env = make_env(config=settings, wafer_count=3)
            self.assertEqual([w["release_at_s"] for w in env.get_wafer_history().values()], [18]*3)
        self.assertEqual(make_env().get_metrics()["total"], 25)

    def test_v2_path_requires_expected_device_and_preserves_explicit_config(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"scenarios/task1-v2-25/case.json"
            path.parent.mkdir(parents=True)
            path.write_bytes(CASE.read_bytes())
            with self.assertRaises(FileNotFoundError):
                make_env(path)
            self.assertEqual(make_env(path, config=load_config()[0]).reset(), make_env(CASE).reset())
            self.assertEqual(make_env(json.loads(path.read_bytes())).reset(), make_env(CASE).reset())
            wrong = Path(tmp)/"scenarios/task1-v2-50/case.json"
            wrong.parent.mkdir()
            wrong.write_bytes(CASE.read_bytes())
            with self.assertRaisesRegex(ValueError, "片数"):
                make_env(wrong)

    def test_memory_inputs_match_files_and_survive_caller_edits(self):
        case = json.loads(CASE.read_text())
        devices = load_config()[0]
        case["faults"] = [["PM1", 8, 12]]
        env = make_env(case, config=devices)
        case["batch"]["W01"][1] = 30
        case["faults"][0][1] = 9
        devices["PM"]["clean_s"] = 1
        self.assertEqual(env.reset(), make_env(CASE).reset())
        self.assertEqual(env.step({}, next_decision_at=10)[-1]["time"], 8)
        with self.assertRaisesRegex(ValueError, "未知场景字段"):
            make_env(dict(case, config=devices))

    def test_frame(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["--scenario", str(CASE)]), 0)
        obs = json.loads(out.getvalue())["obs"]
        self.assertEqual(obs["recipe_ids"], ["A", "B"])
        self.assertEqual(obs["F"], [[1, 1, 0], [1, 0, 0]])

    def test_fault_hidden_and_instances_independent(self):
        case = json.loads(CASE.read_text())
        case["faults"] = [["PM1", 8, 12]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "case.json"
            path.write_text(json.dumps(case))
            first, second = make_env(path), make_env(CASE)
            self.assertEqual(first.reset(), second.reset())
            self.assertEqual(first.step({}, next_decision_at=10)[-1]["time"], 8)
            self.assertEqual(second.get_metrics()["elapsed_s"], 0)

    def test_pm_fault_hidden_until_interruption_return_and_recovery(self):
        env = make_env(PM_CASE)
        normal = make_env(dict(json.loads(PM_CASE.read_text(encoding="utf-8")), faults=[]))
        self.assertEqual(env.reset(), normal.reset())
        for t, commands in [
            (25, {"EFEM": ("LOAD", "A")}), (30, {"TMA": ("PICK", "LL-A")}),
            (40, {"TMA": ("ROTATE", "PM1")}), (45, {"TMA": ("PLACE", "PM1")}), (61, {}),
        ]:
            self.assertEqual(env.step(commands, next_decision_at=t), normal.step(commands, next_decision_at=t))
        self.assertEqual(env.get_logs(), normal.get_logs())
        self.assertEqual(env.get_wafer_history()["W01"]["processing_started_at_s"], 45)
        obs, _, _, _, info = env.step({}, next_decision_at=100)
        self.assertEqual((info["reason"], info["time"]), ("fault", 62))
        self.assertTrue(obs["reentry"]["W01"]["return_required"])
        self.assertEqual(obs["reentry"]["W01"]["remaining_processing_s"], 50)
        for t, commands in [
            (67, {"TMA": ("PICK", "PM1")}), (77, {"TMA": ("ROTATE", "LL-B")}),
            (92, {"TMA": ("PLACE", "LL-B")}), (96, {"EFEM": ("EXIT", None)}),
        ]:
            obs, *_ = env.step(commands, next_decision_at=t)
            self.assertNotIn(("RELOAD", "W01"), env.get_actions()["EFEM"])
        obs, *_ = env.step({}, next_decision_at=97)
        self.assertEqual(obs["devices"]["FOUP"]["reentry_wafer_ids"], ["W01"])
        self.assertIn(("RELOAD", "W01"), env.get_actions()["EFEM"])
        self.assertEqual(env.get_metrics()["fault_returns"], 1)
        obs, _, _, _, info = env.step({}, next_decision_at=300)
        self.assertEqual((info["reason"], info["time"]), ("recovery", 262))
        self.assertEqual(obs["devices"]["PM1"]["remaining_time_s"], 50)
        obs, *_ = env.step({}, next_decision_at=312)
        self.assertEqual(obs["devices"]["PM1"]["state"], "IDLE")

    def test_overlapping_stops_return_twice_and_recover_out_of_order(self):
        env = make_env(CASE.with_name("task1_two_pm_faults.json"))
        result = run_episode(RLAdapter(env), choose)
        m = result["metrics"]
        self.assertTrue(m["all_successful"])
        self.assertEqual((m["completed"], m["processing_interruptions"], m["fault_returns"],
                          m["residence_violation_count"]), (5, 2, 2, 0))
        events = [(e["time"], e["device_id"], e["event"]) for e in env.get_logs()
                  if e["event"] in ("fault", "recovery")]
        self.assertEqual(events, [(95, "PM1", "fault"), (135, "PM2", "fault"),
                                  (150, "PM2", "recovery"), (395, "PM1", "recovery")])

    def test_invalid_inputs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            for bad in ['{"version":1,"version":1}', '{"version":true}',
                        '{"version":1,"config":{}}', CASE.read_text().replace('"A", 0', '"X", 0')]:
                path.write_text(bad)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    make_env(path)

    def test_matrix_retains_unfinished_runs(self):
        with redirect_stdout(StringIO()) as out:
            status = benchmark(["--scenario", str(CASE), "--scenario", str(CASE),
                                "--policy", "tests.test_run_simulation:load_once", "--max-steps", "1"])
        self.assertEqual(status, 1)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["result"]["status"] for r in rows], ["step_limit"] * 2)
        self.assertEqual(rows[0], rows[1])
