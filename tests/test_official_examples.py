"""校验官方示例的组合范围、报告内容和错误检测能力。"""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from tests.official_checks import plans, review
from tests.path_matrix import iter_paths
from tests.run_official_examples import CASES_CN, _run, _write_report
from tests.test_batch_validation import CASES


class OfficialExamplesTests(unittest.TestCase):
    def test_each_permitted_route_appears_once(self):
        for case, totals in (("single", {"A": 80}), ("mix1", {"A": 48, "B": 32}),
                             ("mix2", {"A": 24, "B": 16}), ("mix3", {"A": 40, "B": 40})):
            routes = list(iter_paths(case))
            self.assertEqual(len(routes), len(set(routes)))
            self.assertEqual(Counter(p[0] for p in routes), totals)

    def test_report_links_both_slots_and_both_cleanings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paired = next(p for p in plans("mix1") if p[0] == "paired")
            run = _run(root, "mix1", *paired)
            self.assertFalse(run["error"], run["error"])
            with (root / "paired" / "events.csv").open(encoding="utf-8-sig", newline="") as stream:
                entries = list(csv.DictReader(stream))
            self.assertEqual(len(entries), len(run["trace"]))
            second = [e for e in entries if "W02" in e["关联片号"].split()]
            self.assertEqual([int(e["时刻_s"]) for e in second if e["事件"] == "pressure_changed"], [40, 702])
            self.assertEqual([int(e["时刻_s"]) for e in second if e["事件"] == "cleaning_completed"], [355, 595])
            self.assertEqual([w["回盒"] for w in run["rows"][:2]], [712, 707])

    def test_readable_tables_and_originals_link_same_time_to_correct_step(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = _run(root, "mix1", *next(p for p in plans("mix1") if p[0] == "paired"))
            self.assertFalse(run["error"], run["error"])

            def table(name):
                with (root / "paired" / name).open(encoding="utf-8-sig", newline="") as stream:
                    return list(csv.DictReader(stream))

            events, raw = table("events.csv"), table("raw/events.csv")
            self.assertEqual(len(events), len(raw))
            self.assertNotIn("原始事件", events[0])
            for event, original in zip(events, raw, strict=True):
                self.assertEqual(event["序号"], original["序号"])
                self.assertEqual(event["事件"], json.loads(original["原始事件"])["event"])
            self.assertEqual(events[0]["决策步"], "")
            self.assertEqual([(e["事件"], e["决策步"]) for e in events if e["时刻_s"] == "40"],
                             [("pressure_changed", "2"), ("boundary", "2"), ("PICK", "3")])
            decisions = table("decisions.csv")
            self.assertEqual(decisions[2]["TMA"], "PICK LL-A")
            self.assertEqual(decisions[2]["间隔_s"], "5")
            self.assertIn(["PICK", "LL-A"], json.loads(table("raw/decisions.csv")[1]["返回时可选动作"])["TMA"])
            self.assertEqual(table("wafers.csv")[1]["在制_s"], "692")
            self.assertEqual(table("raw/wafers.csv")[1]["末道清洁结束"], "595")
            self.assertIn("E0037", (root / "paired/review.txt").read_text(encoding="utf-8"))

    def test_offline_template_embeds_safe_recoverable_json(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = dict(created="test", runs=[], probes=[], labels=CASES_CN,
                        cases={"A": "</script><script>bad()</script>"})
            _write_report(root, data)
            html = (root / "index.html").read_text(encoding="utf8")
            self.assertNotIn("{{SCRIPT}}", html)
            self.assertNotIn("{{DATA}}", html)
            self.assertNotIn("<script>bad()", html)
            payload = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
            self.assertEqual(json.loads(payload), data)

    def test_review_detects_shortened_cleaning_despite_correct_final_metrics(self):
        recipes = CASES["single"][0]
        _, batch, plan, expected, path = next(p for p in plans("single") if p[4])
        env = ClusterToolEnv(recipes=recipes, batch=batch, check_invariants=True)
        for until, actions in plan:
            env.step(actions, next_decision_at=until)
        events = env.get_logs()
        self.assertEqual(len(review(env, events, recipes, batch, expected, path)), 1)
        next(e for e in events if e["event"] == "cleaning_completed")["time"] -= 1
        with self.assertRaisesRegex(AssertionError, "清洁"):
            review(env, events, recipes, batch, expected, path)
