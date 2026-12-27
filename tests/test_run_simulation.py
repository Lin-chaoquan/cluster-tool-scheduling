"""正式 DES 入口与策略回调契约。"""
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from environment import ClusterToolEnv
from rl_adapter import RLAdapter
from run_simulation import main, run_episode, select_actions


def load_once(obs, actor, rows, mask, prefix):
    name = "LOAD_LAST" if actor == "EFEM" else "WAIT"
    return next(row["candidate_id"] for row, ok in zip(rows, mask)
                if ok and row["command"][0] == name)


class RunnerTests(unittest.TestCase):
    def test_count_cli_does_not_override_fixed_inputs(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["--wafer-count", "50"]), 0)
        self.assertEqual(json.loads(output.getvalue())["obs"]["F"], [[50, 50, 0]])
        for args in (["--wafer-count", "51"], ["--split", "test"], ["--pm-faults"],
                     ["--dataset", "x", "--config", "x"],
                     ["--scenario", "tests/fixtures/task1_mixed.json", "--wafer-count", "50"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as e:
                main(args)
            self.assertEqual(e.exception.code, 2)

    def test_default_frame(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main([]), 0)
        frame = json.loads(output.getvalue())
        self.assertEqual(frame["status"], "ready")
        self.assertEqual(frame["obs"]["F"], [[25, 25, 0]])
        self.assertEqual(frame["info"]["time"], 0)

    def test_limit(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["--policy", "tests.test_run_simulation:load_once",
                                   "--max-steps", "1"]), 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "step_limit")
        self.assertIsNone(report["metrics"]["makespan_s"])

    def test_bad_selection_does_not_advance(self):
        adapter = RLAdapter(ClusterToolEnv())
        obs, info = adapter.reset()
        with self.assertRaisesRegex(ValueError, "TMA"):
            select_actions(adapter, obs, info, lambda *a: -1 if a[1] == "TMA" else load_once(*a))
        self.assertEqual(adapter.observe(), obs)

    def test_finished_batch(self):
        from tests.paired_path import paired_steps
        from tests.test_batch_validation import CASES
        recipes, _ = CASES["mix1"]
        batch = {f"W{i+1:02}": (tuple(recipes)[i % 2], 0) for i in range(25)}
        adapter = RLAdapter(ClusterToolEnv(recipes=recipes, batch=batch))
        schedule = {}
        now = 0
        for until, commands in paired_steps("mix1"):
            schedule[now] = (until, commands)
            now = until

        def choose(obs, actor, rows, mask, prefix):
            command = schedule[obs["time_s"]][1].get(actor, ("WAIT", None))
            return next(r["candidate_id"] for r in rows if r["command"] == command)

        report = run_episode(adapter, choose, next_time=lambda obs, info: schedule[info["time"]][0])
        self.assertEqual(report["status"], "finished")
        self.assertEqual(report["metrics"]["completed"], 25)
        self.assertEqual(report["time"], 9236)
