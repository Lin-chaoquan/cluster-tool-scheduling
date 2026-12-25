"""赛题各类配方的单片路径验证，不生成训练数据或定义基准策略。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from simulator.config import DEFAULT_CONFIG
from tests.single_path import demo_report, verify_path


class InterfaceTests(unittest.TestCase):
    def single_env(self, *, faults=(), processing_fault=None, **empty_rotation):
        config = json.loads(DEFAULT_CONFIG.with_name("device_models.json").read_text(encoding="utf-8"))
        if processing_fault:
            config["PM"]["processing_fault"] = processing_fault
        config["TM"]["empty_rotation"].update(empty_rotation)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "devices.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return ClusterToolEnv(batch={"W": ("single", 0)}, faults=faults, config=path)

    def test_recipes(self):
        cases = {
            "single": [[200] * 4 + [300] * 5],
            "mix1": [[200] * 4 + [300] * 3 + [0] * 2, [200] * 4 + [0] * 3 + [150] * 2],
            "mix2": [[180] * 2 + [0] * 2 + [300] * 3 + [0] * 2,
                     [0] * 2 + [170] * 2 + [0] * 3 + [150] * 2],
            "mix3": [[50] * 2 + [0] * 2 + [100] * 5, [0] * 2 + [150] * 2 + [130] * 5],
        }
        for name, rows in cases.items():
            recipes = {str(index): row for index, row in enumerate(rows)}
            for recipe_id, durations_s in recipes.items():
                with self.subTest(scene=name, recipe=recipe_id):
                    first = next(index for index in range(4) if durations_s[index])
                    second = next(index for index in range(4, 9) if durations_s[index])
                    env = ClusterToolEnv(recipes=recipes, batch={"W": (recipe_id, 0)})
                    result = verify_path(env, recipe_id, f"PM{first + 1}", f"PM{second + 1}")
                    expected_s = 192 + durations_s[first] + durations_s[second]
                    self.assertEqual(result["makespan_s"], expected_s)
                    self.assertEqual(result["residence_violation_count"], 0)

    def test_fault_replay(self):
        """续作同样须先回盒。重置后同一时刻产生相同的中断记录。"""
        env = self.single_env(faults=[("PM2", 100, 125)], processing_fault="resume")

        def trial():
            env.reset(seed=42)
            with self.assertRaisesRegex(RuntimeError, "回盒重投"):
                verify_path(env, "single", "PM2", "PM6")
            self.assertEqual(env.simulator.now, 100)
            self.assertEqual(env.observe()["reentry"]["W"]["remaining_processing_s"], 145)
            return env.get_logs()

        self.assertEqual(trial(), trial())

    def test_normal_demo_stops_on_interruption(self):
        env = self.single_env(faults=[("PM2", 100, 125)])
        with self.assertRaisesRegex(RuntimeError, "回盒重投"):
            verify_path(env, "single", "PM2", "PM6")

    def test_wait_for_final_clean(self):
        """末次清洁于 640 秒启动，暂停 20 秒后于 710 秒完成。"""
        env = self.single_env(faults=[("PM6", 660, 680)])
        result = verify_path(env, "single", "PM2", "PM6")
        self.assertEqual(result["makespan_s"], 710)
        returned_at = next(entry["time"] for entry in env.get_logs()
                           if entry.get("returned") == 1)
        self.assertEqual(returned_at, 692)

    def test_demo_preposition_changes_timing_and_report(self):
        for allow, expected_s in [(True, 692), (False, 702)]:
            with self.subTest(allow_preposition=allow):
                env = self.single_env(allow_preposition=allow)
                report = demo_report(env)
                self.assertEqual(report["makespan_s"], expected_s)
                self.assertEqual(report["rules"]["TM"]["empty_rotation"]["allow_preposition"], allow)
                self.assertEqual(report["空手旋转规则"]["状态"], "已确认")
                self.assertEqual(report["空手旋转规则"]["取片口尚未就绪时提前空转"],
                                 "允许" if allow else "禁止")

    def test_invalid_joint_action_is_rejected_atomically(self):
        env = ClusterToolEnv()
        before = env.observe()
        with self.assertRaises(ValueError):
            env.step({"EFEM": ("LOAD", "single"), "TMA": ("PICK", "PM1")})
        self.assertEqual(before, env.observe())
        self.assertIsNone(env.get_metrics()["makespan_s"])

    def test_manual_fault_updates_health_feature(self):
        env = ClusterToolEnv()
        env.set_fault("PM1")
        self.assertEqual(env.observe()["resources"]["PM1"][1], 0)
        env.set_fault("PM1", False)
        self.assertEqual(env.observe()["resources"]["PM1"][1], 1)
