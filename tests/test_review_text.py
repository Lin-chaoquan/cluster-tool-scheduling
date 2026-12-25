"""用真实双片轨迹核对文本可检索性、同刻顺序及控制权交还信息。"""
import json
import re
import unittest
from math import inf, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from tests.official_checks import review
from tests.paired_path import paired_steps
from tests.review_text import write_review
from tests.test_batch_validation import CASES
from tests.test_decimal_timing import run_probe


class ReviewTextTests(unittest.TestCase):
    def render(self, events, rows, steps, metrics):
        with TemporaryDirectory() as folder:
            directory = Path(folder) / "mix1" / "paired"
            directory.mkdir(parents=True)
            write_review(directory, events, rows, steps, metrics)
            return (directory / "review.txt").read_text(encoding="utf-8")

    def test_mixed_pair_includes_both_wafers_and_each_event_once(self):
        recipes, _ = CASES["mix1"]
        batch = {"W01": ("A", 0), "W02": ("B", 0)}
        env = ClusterToolEnv(recipes=recipes, batch=batch)
        steps, now = [], 0
        for until, commands in paired_steps("mix1"):
            _, _, done, _, info = env.step(commands, next_decision_at=until)
            steps.append({"发令_s": now, "联合动作": json.dumps(commands),
                          "指定返回_s": until, "实际返回_s": info["time"]})
            now = info["time"]
            if done:
                break
        events = env.get_logs()
        rows = review(env, events, recipes, batch, 712)
        report = self.render(events, rows, steps, env.get_metrics())
        self.assertIn("混 Run 1  /  双片并行", report)
        self.assertRegex(report, r"\[W01\].*回盒 712 s（第 2 片）")
        self.assertRegex(report, r"\[W02\].*回盒 707 s（第 1 片）")
        self.assertRegex(report, r"PM9 +390–540（150 s） +驻留 5 s +清洁 545–595（50 s）")
        self.assertRegex(report, r"TBS-B.OUT +560–562（2 s） +就绪后等取 0 s")
        numbers = re.findall(r"^ [ !] E(\d+) ", report, re.MULTILINE)
        self.assertEqual(list(map(int, numbers)), list(range(1, len(events) + 1)))
        self.assertEqual(report.count("[t=40 s]"), 1)
        block = report.split("[t=40 s]")[1].split("[t=45 s]")[0]
        self.assertRegex(block, r"LL-A\.1.*W01.*LL-A\.2.*W02")
        self.assertLess(block.index("D002"), block.index("#3"))
        self.assertRegex(report, r"D002 +15 → 40 s +EFEM LOAD B")
        self.assertNotIn("null", report)

    def test_calendar_keeps_adjacent_times_and_marks_damage(self):
        env = run_probe("late")
        text = self.render(env.get_logs(), [], [], env.get_metrics())
        self.assertIn(f"[t={nextafter(275.04, inf)} s]", text)
        self.assertRegex(text, r"! E\d+ +PM1 +.*W01.*判损.*275\.04")

    def test_failed_command_without_result_still_has_an_audit_record(self):
        steps = [{"发令_s": 0, "联合动作": "{}", "指定返回_s": 12.5, "实际返回_s": None}]
        text = self.render([], [], steps, {})
        self.assertIn("未完工", text)
        self.assertIn("未生成经核对的逐片记录", text)
        self.assertIn("未返回（计划 12.5 s）", text)
        self.assertNotIn("None", text)
