"""适配器的候选关联、条件掩码、有效事件与区间统计。"""
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from rl_adapter import RLAdapter
from simulator.actions import Action
from simulator.config import load_config
from tests.paired_path import paired_steps
from tests.test_rl_observation import load_pm
from tests.test_rl_parity import fault_steps
from tests.test_batch_validation import CASES


def candidate(info, actor, name, target=None):
    return next(row for row in info["candidates"][actor] if row["command"] == (name, target))


class RLAdapterTests(unittest.TestCase):
    def make_adapter(self, *, reserve=False, preposition=True, initial="LL-A", faults=(),
                     reverse=False, **kwargs):
        config, *_ = load_config()
        if reverse:
            config["EFEM"]["initial"].update(load_device="LL-B", unload_device="LL-A")
        rotation = config["TM"]["empty_rotation"]
        rotation.update(reserve_target=reserve, allow_preposition=preposition)
        rotation["initial_facing"]["TMA"] = initial
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "devices.json"
        path.write_text(json.dumps(config), encoding="utf8")
        env = ClusterToolEnv(batch={"one": ("single", 0)}, config=path,
                             faults=faults, check_invariants=True)
        return RLAdapter(env, **kwargs)

    def test_candidates_link_exact_snapshot_rows_and_keep_ordinary_commands(self):
        adapter = self.make_adapter()
        obs, info = adapter.reset(seed=8)
        load = candidate(info, "EFEM", "LOAD", "single")
        self.assertEqual((load["recipe_row"], load["wafer_row"], load["resource_row"]), (0, None, 9))
        self.assertEqual((load["source"], load["destination"], load["duration_s"]), ("FOUP", "LL-A", 15))
        # 外部改写输出也不会改变现场或下一次读取。
        load["command"] = ("EXIT", None)
        obs, _, _, _, info = adapter.step({"EFEM": load["candidate_id"]}, next_decision_at=25)
        pick = candidate(info, "TMA", "PICK", "LL-A")
        self.assertEqual(obs["wafer_ids"][pick["wafer_row"]], "one")
        self.assertEqual(pick["reserved_port"], "LL-A")
        obs, _, _, _, info = adapter.step({"TMA": pick["candidate_id"]})
        turn = candidate(info, "TMA", "ROTATE", "PM2")
        self.assertEqual((turn["wafer_row"], turn["resource_row"], turn["transfer_mode"]), (0, 1, "NORMAL"))
        self.assertEqual((turn["source"], turn["destination"], turn["reserved_port"]), ("LL-A", "PM2", None))
        self.assertEqual(info["dt"], 5)
        self.assertEqual(info["seed"], 8)
        self.assertEqual(adapter.observe(), obs)
        self.assertEqual(adapter.reset()[0]["time_s"], 0)

    def test_reversed_locks_keep_resource_rows_but_change_destination(self):
        adapter = self.make_adapter(reverse=True, initial="LL-B")
        obs, info = adapter.reset()
        load = candidate(info, "EFEM", "LOAD", "single")
        self.assertEqual((load["resource_row"], load["destination"], load["reserved_port"]), (10, "LL-B", "LL-B"))
        self.assertEqual([obs["resources"][key][7] for key in ("LL-A", "LL-B")], [0, 1])
        obs, *_, info = adapter.step({"EFEM": load["candidate_id"]}, next_decision_at=25)
        self.assertEqual(obs["ll_slots"]["LL-B"]["fifo"], (0,))
        self.assertEqual(candidate(info, "TMA", "PICK", "LL-B")["wafer_row"], 0)

    def test_all_mask_paths_match_exhaustive_joint_validation(self):
        # 掩码必须保留能补齐的前缀。即使目标相同，只有双方都需要独占端口才冲突。
        for reserve in (False, True):
            adapter = self.make_adapter(initial="PM1", reserve=reserve)
            env = adapter.env
            env.step({})  # 10 秒时空退片腔抽气完毕，已无后续事件。
            snapshot = env.observe(), env.get_logs()
            candidates = adapter.get_candidates()
            heads = tuple(candidates)
            legal = set()
            for combination in product(*candidates.values()):
                commands = {h: row["command"] for h, row in zip(heads, combination)}
                if all(command[0] == "WAIT" for command in commands.values()):
                    continue
                try:
                    env.validate_joint_action(commands)
                except ValueError:
                    continue
                legal.add(tuple(row["candidate_id"] for row in combination))
            for n, head in enumerate(heads):
                for prefix in {combo[:n] for combo in legal}:
                    selected = dict(zip(heads, prefix))
                    expected = {combo[n] for combo in legal if combo[:n] == prefix}
                    mask = adapter.get_conditional_mask(head, selected)
                    self.assertEqual({i for i, allowed in enumerate(mask) if allowed}, expected)
            self.assertEqual(snapshot, (env.observe(), env.get_logs()))

    def test_wait_busy_heads_and_invalid_submissions(self):
        adapter = self.make_adapter(preposition=False)
        _, info = adapter.reset()
        self.assertEqual(info["action_mask"], adapter.get_action_mask())
        _, _, _, _, info = adapter.step({}, next_decision_at=10)
        self.assertEqual(info["action_mask"]["EFEM"], [False, True])
        self.assertEqual(adapter.get_conditional_mask("EFEM", {}, next_decision_at=10.5), [True, True])
        before = adapter.env.observe(), adapter.env.get_logs()
        for invalid in ({}, {"EFEM": -1}, {"TMB": True}, {"TMA": 1.0}, {"unknown": 0}, {"EFEM": 2}):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    adapter.validate_joint_action(invalid)
                with self.assertRaises(ValueError):
                    adapter.step(invalid)
        with self.assertRaises(ValueError):
            adapter.get_conditional_mask("TMA", {})
        with self.assertRaises(ValueError):
            adapter.get_action_mask(next_decision_at=10)
        self.assertEqual(before, (adapter.env.observe(), adapter.env.get_logs()))
        adapter.validate_joint_action({}, next_decision_at=10.5)
        adapter.step({}, next_decision_at=10.5)
        _, _, _, _, info = adapter.step({"EFEM": 1}, next_decision_at=11)
        self.assertEqual(info["action_mask"]["EFEM"], [])
        self.assertEqual(adapter.get_conditional_mask("TMA", {}), [True])
        self.assertEqual(adapter.get_conditional_mask("TMB", {"TMA": 0}), [True])

    def test_auto_wait_respects_rotation_decisions_faults_and_absolute_time(self):
        for settings, until, expected in [
            ({}, None, (10, "event", 0)),  # 仍可提前旋转
            ({"preposition": False}, None, (25, "event", 3)),
            ({"preposition": False, "auto_wait": False}, None, (10, "event", 0)),
            ({"preposition": False}, 12.5, (12.5, "decision", 0)),
            ({"preposition": False, "faults": [("PM1", 11, 13)]}, None, (11, "fault", 1)),
        ]:
            with self.subTest(settings=settings):
                adapter = self.make_adapter(**settings)
                _, reward, done, truncated, info = adapter.step({"EFEM": 1}, next_decision_at=until)
                self.assertEqual((info["time"], info["reason"], info["auto_wait_steps"]), expected)
                self.assertEqual(info["dt"], expected[0])
                self.assertEqual((reward, done, truncated), (0.0, False, False))
                if expected[1] == "fault":
                    *_, info = adapter.step({})
                    self.assertEqual((info["reason"], info["dt"]), ("recovery", 2))

    def test_load_refill_changes_state_and_wait_integral(self):
        for second, expected in (("LOAD", 10), ("LOAD_REFILL", 5)):
            adapter = RLAdapter(ClusterToolEnv(batch={f"W{i}": ("single", 0) for i in range(3)}))
            *_, info = adapter.step({"EFEM": 1}, next_decision_at=15)
            load = candidate(info, "EFEM", second, "single")
            self.assertEqual(load["action_type"], "LOAD")
            self.assertEqual(load["transfer_mode"], "REFILL" if second == "LOAD_REFILL" else "NORMAL")
            obs, *_, info = adapter.step({"EFEM": load["candidate_id"]}, next_decision_at=40)
            self.assertEqual(obs["resources"]["LL-A"][6], int(second == "LOAD_REFILL"))
            pick = candidate(info, "TMA", "PICK", "LL-A")
            *_, info = adapter.step({"TMA": pick["candidate_id"]}, next_decision_at=50)
            self.assertEqual(info["interval"]["ready_wait_s"], expected)

    def test_interval_spans_completion_damage_and_actual_departure(self):
        adapter = RLAdapter(load_pm())
        _, _, _, _, info = adapter.step({}, next_decision_at=271)
        self.assertEqual(info["interval"]["ready_wait_s"], 26)
        self.assertEqual(info["interval"]["completed_stages"],
                         [dict(time_s=245, wafer_id="W", pm_id="PM1", stage=1)])
        pick = candidate(info, "TMA", "PICK", "PM1")
        *_, info = adapter.step({"TMA": pick["candidate_id"]}, next_decision_at=276)
        self.assertEqual(info["reason"], "damage")
        self.assertEqual(info["interval"]["ready_wait_s"], 0)
        self.assertEqual(info["interval"]["residence_violation_count"], 1)
        self.assertEqual(info["interval"]["damaged_count"], 1)
        first = info["interval"]["residence_overtime_s"]
        *_, info = adapter.step({}, next_decision_at=276)
        self.assertEqual(info["interval"]["residence_violation_count"], 0)
        self.assertEqual(first + info["interval"]["residence_overtime_s"], 1)

    def test_reentry_and_exit_binding_and_final_interval(self):
        recipes, _ = CASES["single"]
        adapter = RLAdapter(ClusterToolEnv(recipes=recipes, batch={"W01": ("A", 0)},
                                           faults=[("PM1", 125, 150)]))
        obs, info = adapter.reset()
        for until, commands in fault_steps(recipes["A"]):
            ids = {}
            for head, command in commands.items():
                row = candidate(info, head, *command)
                if command[0] == "EXIT":
                    self.assertEqual((row["source"], row["destination"], row["wafer_row"]), ("LL-B", "FOUP", 0))
                if command[0] == "RELOAD":
                    self.assertEqual((row["wafer_row"], row["reentry_row"], row["recipe_row"]), (None, 0, 0))
                    self.assertEqual(obs["reentry_ids"], ("W01",))
                    self.assertEqual(info["interval"]["fault_returns"], 1)
                    self.assertEqual(info["interval"]["completed"], 0)
                ids[head] = row["candidate_id"]
            obs, _, done, _, info = adapter.step(ids, next_decision_at=until)
        self.assertTrue(done)
        self.assertEqual(info["interval"]["completed"], 1)
        self.assertTrue(all(not mask for mask in info["action_mask"].values()))
        with self.assertRaises(RuntimeError):
            adapter.validate_joint_action({})

    def test_all_thirteen_commands_have_reversible_candidate_rows(self):
        recipes, _ = CASES["single"]
        batch = {f"W{i:02}": ("A", 0) for i in (1, 2, 3)}
        seen = set()

        def issue(until, commands):
            rows = adapter.get_candidates()
            ids = {}
            for head, options in rows.items():
                for row in options:
                    name, _ = row["command"]
                    suffix = "" if row["transfer_mode"] == "NORMAL" else "_" + row["transfer_mode"]
                    self.assertEqual(row["action_type"] + suffix, name)
                    seen.add(name)
                    if row["command"] == commands.get(head):
                        ids[head] = row["candidate_id"]
            self.assertEqual(ids.keys(), commands.keys())
            adapter.validate_joint_action(ids, next_decision_at=until)
            return adapter.step(ids, next_decision_at=until)

        # 双片轨迹中加投第三片，使退片腔的 EXIT_LAST 可选。
        adapter = RLAdapter(ClusterToolEnv(recipes=recipes, batch=batch))
        for until, commands in paired_steps("single"):
            if adapter.observe()["time_s"] == 100:
                commands = {**commands, "EFEM": ("LOAD", "A")}
            if commands.get("EFEM") == ("EXIT", None):
                issue(until, {**commands, "EFEM": ("EXIT_LAST", None)})
                break
            issue(until, commands)

        # 在同一配方库存中同时保留初投片、故障重投片。先装初投片，再重投补位。
        adapter = RLAdapter(ClusterToolEnv(recipes=recipes, batch=batch, faults=[("PM1", 125, 150)]))
        for until, commands in fault_steps(recipes["A"]):
            if until == 25:
                commands = {"EFEM": ("LOAD_LAST", "A")}
            issue(until, commands)
            if until == 160:
                break
        issue(175, {"EFEM": ("LOAD", "A")})
        obs, *_ = issue(190, {"EFEM": ("RELOAD_REFILL", "W01")})
        self.assertEqual(obs["reentry_ids"], ())
        self.assertEqual(obs["ll_slots"]["LL-A"]["fifo"], (1, 0))
        self.assertEqual(seen, {action.value for action in Action})
