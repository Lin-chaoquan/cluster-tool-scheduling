"""使用统一环境的公开输入核对强化学习状态映射，时间均为仿真秒。"""
import unittest
from copy import deepcopy

from environment import ClusterToolEnv
from rl_adapter.observation import encode_observation


def view(env, scale=300):
    return encode_observation(env.observe(), env.get_rules(), env.get_actions(), time_scale_s=scale)


def load_pm():
    """单片在第 45 秒进入 PM1。"""
    env = ClusterToolEnv(batch={"W": ("single", 0)}, check_invariants=True)
    env.step({"EFEM": ("LOAD", "single")}, next_decision_at=25)
    env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=30)
    env.step({"TMA": ("ROTATE", "PM1")}, next_decision_at=40)
    env.step({"TMA": ("PLACE", "PM1")}, next_decision_at=45)
    return env


class RLObservationTests(unittest.TestCase):
    def test_batch_rows_and_feature_order(self):
        recipes = {"unused": [1] * 9, "B": [60, 0, 0, 0, 0, 90, 0, 0, 0], "A": [200] * 9}
        env = ClusterToolEnv(recipes=recipes, batch={"first": ("A", 10), "other": ("B", 0)})
        obs = view(env)
        expected = ("PM1", "PM2", "PM3", "PM4", "PM5", "PM6", "PM7", "PM8", "PM9",
                    "LL-A", "LL-B", "TBS-A.IN", "TBS-A.OUT", "TBS-B.IN", "TBS-B.OUT",
                    "TMA", "TMB", "EFEM")
        self.assertEqual(tuple(obs["resources"]), expected)
        self.assertEqual(obs["resource_ids"], expected)
        self.assertEqual([len(row) for row in obs["resources"].values()], [8] * 11 + [2] * 4 + [26, 24, 11])
        self.assertEqual(obs["W"], [])
        self.assertEqual(obs["recipe_ids"], ("B", "A"))
        self.assertEqual(obs["F"], [[1, 1, 0], [1, 0, 0]])
        self.assertEqual(obs["P"][0], [.2, 0, 0, 0, 1, 0, 0, 0, 0, .3, 0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(obs["resources"]["EFEM"], [0, 0, 1] + [0] * 8)
        env.step({"EFEM": ("LOAD", "B")}, next_decision_at=6)
        obs = view(env)
        self.assertEqual(obs["wafer_ids"], ("other",))
        self.assertEqual(obs["recipe_row"], [0])
        self.assertEqual(obs["W"][0], [1, 0, 0] + [0] * 17 + [1, 0, 0, 0, .2, 1, .3, 1])
        self.assertEqual(obs["G"], [2, 0, .02])
        self.assertEqual(obs["resources"]["EFEM"], [1, 0, 0, 1, .03, 1, 0, 0, 0, 1, 0])
        env.step({}, next_decision_at=15)
        env.step({"EFEM": ("LOAD", "A")}, next_decision_at=27)
        obs = view(env)
        self.assertEqual(obs["wafer_ids"], ("first", "other"))
        self.assertEqual(obs["recipe_row"], [1, 0])
        self.assertEqual(obs["ll_slots"]["LL-A"]["fifo"], (1,))
        self.assertEqual(obs["resources"]["EFEM"], [1, 0, 0, 1, .01, 0, 1, 0, 0, 1, 0])

    def test_refill_flag_and_fifo_after_replacing_slot_one(self):
        env = ClusterToolEnv(batch={f"W{i}": ("single", 0) for i in range(3)})
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=15)
        env.step({"EFEM": ("LOAD_REFILL", "single")}, next_decision_at=20)
        obs = view(env)
        self.assertEqual(obs["resources"]["LL-A"], [1, 0, 0, 1, 1, 0, 1, 1])
        self.assertEqual(obs["ll_slots"]["LL-A"]["reserved_slot_id"], "LL-A.2")
        env.step({}, next_decision_at=40)
        self.assertEqual(view(env)["resources"]["LL-A"], [0, 1, 0, 2, 0, 0, 1, 1])
        env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=42)
        obs = view(env, 1)
        self.assertEqual(obs["resources"]["TMA"][:6], [1, 0, 0, 0, 0, 3])
        self.assertEqual(obs["ll_slots"]["LL-A"]["fifo"], (0, 1))
        self.assertEqual([w[21] for w in obs["W"]], [0, 2])
        env.step({}, next_decision_at=45)
        self.assertEqual(view(env, 1)["resources"]["LL-A"], [1, 0, 10, 1, 0, 0, 0, 1])
        env.step({"TMA": ("ROTATE", "PM1")}, next_decision_at=50)
        tma = view(env, 1)["resources"]["TMA"]
        self.assertEqual(tma[:6], [0, 1, 0, 0, 1, 5])
        self.assertEqual(tma[6:16], [1] + [0] * 9)
        self.assertEqual(tma[16:], [0, 0, 1] + [0] * 7)
        env.step({}, next_decision_at=55)
        env.step({"EFEM": ("LOAD", "single"), "TMA": ("PLACE", "PM1")}, next_decision_at=80)
        obs = view(env)
        self.assertEqual(obs["ll_slots"]["LL-A"], dict(slots={"LL-A.1": 2, "LL-A.2": 1},
                                                        fifo=(1, 2), reserved_slot_id=None))
        self.assertEqual([row["is_queue_head"] for row in obs["W_extra"]], [False, True, False])

    def test_last_visible_while_in_transit_and_future_faults_hidden(self):
        env = ClusterToolEnv(faults=[("PM3", 11, 20)])
        other = ClusterToolEnv(faults=[("PM6", 7, 15)])
        for instance in (env, other):
            instance.step({"EFEM": ("LOAD_LAST", "single")}, next_decision_at=4)
        self.assertEqual(view(env), view(other))
        self.assertEqual(view(env)["resources"]["LL-A"], [1, 0, 0, 0, 1, 1, 0, 1])

    def test_completed_summary_and_timeout_during_pick(self):
        env = load_pm()
        env.step({}, next_decision_at=271)
        row = view(env, 1)["W"][0]
        self.assertEqual(row[:4], [0, 1, 0, 1])
        self.assertEqual(row[21:], [26, 4, 1, 0, 0, 300, 5])
        env.step({"TMA": ("PICK", "PM1")}, next_decision_at=275)
        self.assertEqual(view(env)["W"][0][21:24], [0, 0, 1])
        env.step({}, next_decision_at=276)
        obs = view(env)
        self.assertLess(obs["W"][0][22], 0)
        self.assertTrue(obs["W_extra"][0]["is_damaged"])
        env.step({}, next_decision_at=276)
        self.assertEqual(view(env)["W"][0][21:24], [0, 0, 0])
        self.assertEqual(view(env, 1)["resources"]["PM1"], [0, 0, 0, 1, 0, 0, 1, 50])
        env.step({"TMA": ("ROTATE", "LL-B")}, next_decision_at=286)
        env.step({"TMA": ("PLACE", "LL-B")}, next_decision_at=301)
        env.step({"EFEM": ("EXIT", None)}, next_decision_at=303)
        self.assertEqual(view(env)["resources"]["EFEM"][-3:], [0, 0, 0])
        env.step({}, next_decision_at=306)
        obs = view(env)
        self.assertEqual(obs["W"], [])
        self.assertEqual(obs["recipe_ids"], ("single",))
        self.assertEqual(obs["F"], [[0, 0, 0]])
        self.assertEqual(obs["resources"]["EFEM"][-6:], [0] * 6)

    def test_tbs_and_second_stage_summary(self):
        env = load_pm()
        env.step({}, next_decision_at=245)
        env.step({"TMA": ("PICK", "PM1")}, next_decision_at=250)
        env.step({"TMA": ("ROTATE", "TBS-A.IN")}, next_decision_at=260)
        env.step({"TMA": ("PLACE", "TBS-A.IN")}, next_decision_at=285)
        obs = view(env)
        self.assertEqual(obs["resources"]["TBS-A.IN"], [.1, 1])
        self.assertEqual(obs["W"][0][3:21].index(1), 11)
        env.step({}, next_decision_at=315)
        env.step({"TMB": ("PICK", "TBS-A.IN")}, next_decision_at=320)
        self.assertEqual(view(env)["W"][0][3:21].index(1), 16)
        env.step({"TMB": ("ROTATE", "PM5")}, next_decision_at=330)
        env.step({"TMB": ("PLACE", "PM5")}, next_decision_at=635)
        obs = view(env)
        self.assertEqual(obs["W"][0][:3], [0, 0, 1])
        self.assertEqual(obs["W"][0][21:], [0, .1, 1, 0, 0, 0, 0])

    def test_fault_return_only_creates_reentry_row_while_in_foup(self):
        env = load_pm()
        env.step({}, next_decision_at=125)
        for i in range(1, 5):
            env.set_fault(f"PM{i}")
        obs = view(env)
        self.assertEqual(obs["resources"]["PM1"], [0, 0, 0, 0, 1, 0, 0, 0])
        self.assertTrue(obs["W_extra"][0]["return_required"])
        self.assertEqual(obs["W_extra"][0]["remaining_processing_s"], 120)
        self.assertEqual(obs["reentry"], [])
        env.step({"TMA": ("PICK", "PM1")}, next_decision_at=130)
        self.assertEqual(view(env, 1)["resources"]["PM1"], [0, 0, 0, 0, 0, 1, 0, 50])
        env.step({"TMA": ("ROTATE", "LL-B")}, next_decision_at=140)
        env.step({"TMA": ("PLACE", "LL-B")}, next_decision_at=155)
        env.step({"EFEM": ("EXIT", None)}, next_decision_at=157)
        self.assertEqual(view(env, 1)["resources"]["EFEM"], [0, 1, 0, 1, 3, 0, 0, 1, 1, 0, 0])
        self.assertEqual(view(env)["reentry_ids"], ())
        env.step({}, next_decision_at=160)
        obs = view(env)
        self.assertEqual(obs["W"], [])
        self.assertEqual(obs["reentry_ids"], ("W",))
        self.assertEqual(obs["reentry"], [dict(recipe_row=0, interrupted_stage=1, interrupted_pm=0,
                                               can_reload=False, remaining_processing=.4, remaining_processing_s=120)])
        env.set_fault("PM2", False)
        self.assertTrue(view(env)["reentry"][0]["can_reload"])
        env.step({"EFEM": ("RELOAD", "W")}, next_decision_at=161)
        obs = view(env)
        self.assertEqual(obs["reentry"], [])
        self.assertTrue(obs["W_extra"][0]["is_reentry"])
        self.assertFalse(obs["W_extra"][0]["return_required"])

    def test_pure_conversion_invalid_scale_and_non_standard_topology(self):
        env = load_pm()
        raw, rules, actions = env.observe(), env.get_rules(), env.get_actions()
        saved = deepcopy((raw, rules, actions))
        obs = encode_observation(raw, rules, actions)
        obs["F"][0][0] = 99
        obs["P"][0][0] = 99
        obs["resources"]["PM1"][0] = 99
        self.assertEqual((raw, rules, actions), saved)
        for scale in (0, -1, True, "300", float("inf"), float("nan")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                encode_observation(raw, rules, actions, time_scale_s=scale)
        del raw["resources"]["TBS-B.OUT"]
        with self.assertRaisesRegex(ValueError, "18"):
            encode_observation(raw, rules, actions)
