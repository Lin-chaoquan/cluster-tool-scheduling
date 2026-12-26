import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.benchmark import main as benchmark
from evaluation.scenario import make_env
from run_simulation import main
from simulator.config import load_config

CASE = Path(__file__).parent / "fixtures" / "task1_mixed.json"


class EvaluationTests(unittest.TestCase):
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
