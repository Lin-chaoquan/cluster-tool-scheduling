"""两条真实训练记录，事件故意逆序，验证独立性、配置与运行时序。"""
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from rl_adapter import RLAdapter
from scenarios.inspect_v5 import main
from scenarios.v5_loader import V5Dataset
from tests.test_batch_validation import fixed_steps

ROOT = Path(__file__).parent / "fixtures" / "v5"
BASE, JOINT = "train_000_base", "train_000_joint"


class V5Tests(unittest.TestCase):
    def setUp(self):
        self.dataset = V5Dataset(root=ROOT)

    def test_index_batch_and_independent_sampling(self):
        self.assertEqual(len(self.dataset), 2)
        self.assertEqual(self.dataset.case_ids, (BASE, JOINT))
        first = list(self.dataset.iter_envs(shuffle_seed=7))
        second = list(self.dataset.iter_envs(shuffle_seed=7))
        self.assertEqual([i for i, _ in first], [i for i, _ in second])
        self.assertIsNot(first[0][1], second[0][1])
        self.assertEqual(self.dataset.sample_env(seed=7).reset(), self.dataset.sample_env(seed=7).reset())
        env = self.dataset.make_env(JOINT, "resume")
        obs, info = RLAdapter(env).reset(seed=7)
        self.assertEqual(obs["F"], [[9, 9, 0], [10, 10, 0]])
        self.assertEqual(len(obs["resources"]), 18)
        self.assertEqual(env.batch["W10"], ["B", 0])
        self.assertEqual(env.observe()["P"], [(220, 220, 220, 0, 270, 270, 270, 0, 0),
                                              (0, 180, 180, 180, 0, 0, 165, 165, 165)])
        self.assertEqual(info["rules"]["TBS"]["slots_s"], {"IN": 40, "OUT": 3})
        self.assertEqual(info["rules"]["PM"]["processing_fault"], "resume")
        self.assertEqual(self.dataset.make_env(BASE).get_rules()["TBS"]["slots_s"], {"IN": 50, "OUT": 2})
        for kwargs in ({"split": "invalid"}, {"ll_layout": "unknown"}):
            with self.assertRaises(ValueError):
                V5Dataset(root=ROOT, **kwargs)
        with self.assertRaises(KeyError):
            self.dataset.make_env("other")
        with self.assertRaises(ValueError):
            self.dataset.make_env(BASE, "unknown")

    def test_actual_pump_and_vent_boundaries(self):
        for layout, pump_b, vent_a in (("pressure", 8, 12), ("chamber", 12, 8)):
            with self.subTest(layout=layout):
                env = V5Dataset(root=ROOT, ll_layout=layout).make_env(JOINT)
                self.assertEqual(env.observe()["devices"]["LL-B"]["remaining_time_s"], pump_b)
                obs, *_ = env.step({"EFEM": ("LOAD_LAST", "A")}, next_decision_at=22)
                self.assertEqual(obs["devices"]["LL-A"]["remaining_time_s"], 1)
                env.step({}, next_decision_at=23)
                obs, *_ = env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=28)
                self.assertEqual(obs["devices"]["LL-A"]["remaining_time_s"], vent_a)
                obs, *_ = env.step({}, next_decision_at=28 + vent_a)
                self.assertEqual(obs["devices"]["LL-A"]["state"], "ATMOSPHERIC")
                self.assertEqual(env.reset()[0]["devices"]["LL-B"]["remaining_time_s"], pump_b)

    def test_complete_normal_batch(self):
        env = self.dataset.make_env(BASE)
        now = 0
        for i, (recipe, _) in enumerate(env.batch.values()):
            for delay, actions in fixed_steps(recipe, env.recipes[recipe], first=i == 0, last=i == 18):
                now += delay
                _, _, done, blocked, info = env.step(actions, next_decision_at=now)
                self.assertFalse(blocked)
                self.assertEqual(info["time"], now)
        metrics = env.get_metrics()
        self.assertTrue(done and metrics["all_successful"])
        self.assertEqual((metrics["completed"], metrics["makespan_s"]), (19, 9 * 692 + 10 * 542))
        self.assertEqual(metrics["residence_violation_count"], 0)

    def test_hidden_until_fault_and_recovery(self):
        normal = self.dataset.make_env(JOINT)
        failed = self.dataset.make_env(JOINT, "restart")
        self.assertEqual(normal.reset(), failed.reset())
        self.assertEqual(normal.step({}, next_decision_at=399), failed.step({}, next_decision_at=399))
        self.assertEqual(normal.step({}, next_decision_at=501)[-1]["time"], 501)
        for time, state in ((400, True), (500, False)):
            obs, _, _, _, info = failed.step({}, next_decision_at=501)
            self.assertEqual(info["time"], time)
            self.assertEqual(obs["devices"]["PM1"]["is_faulted"], state)

    def test_actual_interruption_return_and_reload(self):
        # W01 在 45 秒开工，200 秒故障，已加工 155 秒。先实际退回，再换 PM2。
        for mode, expected in (("restart", 200), ("resume", 45)):
            with self.subTest(mode=mode):
                env = self.dataset.make_env(BASE, mode)
                for t, cmd in [
                    (25, {"EFEM": ("LOAD_LAST", "A")}), (30, {"TMA": ("PICK", "LL-A")}),
                    (40, {"TMA": ("ROTATE", "PM1")}), (200, {"TMA": ("PLACE", "PM1")}),
                    (205, {"TMA": ("PICK", "PM1")}), (215, {"TMA": ("ROTATE", "LL-B")}),
                    (230, {"TMA": ("PLACE", "LL-B")}), (235, {"EFEM": ("EXIT", None)}),
                    (260, {"EFEM": ("RELOAD_LAST", "W01"), "TMA": ("ROTATE", "LL-A")}),
                    (265, {"TMA": ("PICK", "LL-A")}), (275, {"TMA": ("ROTATE", "PM2")}),
                    (280, {"TMA": ("PLACE", "PM2")}),
                ]:
                    obs, _, _, _, info = env.step(cmd, next_decision_at=t)
                    self.assertEqual(info["time"], t)
                self.assertEqual(obs["devices"]["PM2"]["processing_duration_s"], expected)
                self.assertEqual(env.get_metrics()["fault_returns"], 1)
                obs, *_ = env.step({}, next_decision_at=300)
                self.assertEqual(obs["devices"]["PM1"]["remaining_time_s"], 50)

    def test_bad_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in ("pool", "events"):
                (root / kind).mkdir()
            for field in ("duplicate", "orphan", "missing", "mismatch", "interval", "stage",
                          "count", "cleaning_time", "wlc_limit", "ll_s", "tbs_s", "split"):
                pool, events = (json.loads((ROOT / kind / "train.json").read_text()) for kind in ("pool", "events"))
                if field == "duplicate":
                    events.append(events[0])
                elif field == "orphan":
                    events[0]["case_id"] = "other"
                elif field == "missing":
                    events.pop()
                elif field == "mismatch":
                    events[0]["faults"][0]["start_s"] += 1
                elif field == "interval":
                    events[0]["faults"][0]["end_s"] = 0
                elif field == "stage":
                    pool[0]["recipes"]["A"]["stage1_pm"] = [5]
                elif field == "count":
                    pool[0]["total_wafers"] = 18
                else:
                    pool[0][field] = False
                for kind, data in (("pool", pool), ("events", events)):
                    (root / kind / "train.json").write_text(json.dumps(data))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    V5Dataset(root=root)

    def test_cli(self):
        with redirect_stdout(StringIO()) as out:
            main(["--root", str(ROOT), "--case", JOINT, "--mode", "resume", "--wait-until", "501"])
        for text in ("resident=19/25", "TBS-B.OUT", "PM9", "PM1", "resources=18", "pump_down=8s",
                     "processing_fault=resume", "t=400s  reason=fault", "t=500s  reason=recovery"):
            self.assertIn(text, out.getvalue())
