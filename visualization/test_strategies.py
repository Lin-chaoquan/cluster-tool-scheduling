"""算法切换沿用同一套场景、掩码和评测口径。"""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from visualization.__main__ import Dashboard
from visualization.baselines import fifo, spt
from visualization.onnx_policy import runtime_available
from visualization.session import Session
from visualization.strategies import DEMO, FIFO, SPT, build_strategies


CASE = dict(version=1, recipes={"A": [200] * 4 + [300] * 5},
            batch={"W1": ["A", 0], "W2": ["A", 0]}, faults=[["PM4", 250, 320]])


def custom(obs, actor, rows, mask, prefix):
    return fifo(obs, actor, rows, mask, prefix)


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.dashboard = Dashboard(lambda: Session(CASE, seed=7))
        self.first = self.dashboard.request({"op": "open"})

    def request(self, op, **params):
        return self.dashboard.request(dict(op=op, session=self.first["session"], **params))

    def test_selection_is_per_session_and_preserves_scenario(self):
        self.assertEqual([s["id"] for s in self.first["strategies"]], [DEMO, FIFO, SPT])
        second = self.dashboard.request({"op": "open"})
        self.request("configure", pm="PM1", times={"A": 123.5})
        self.request("play", seconds=80)
        before = self.request("fault", pm="PM3", failed=True)
        self.assertTrue(before["manual"])
        fresh = self.request("policy", policy=SPT, cursor=len(before["logs"]))
        self.assertEqual(fresh["policy"], SPT)
        self.assertEqual(fresh["time"], 0)
        self.assertEqual(fresh["steps"], 0)
        self.assertEqual(fresh["logs"], self.first["logs"])
        self.assertEqual(fresh["timeline"], self.first["timeline"])
        self.assertFalse(fresh["manual"] or fresh["intervened"])
        self.assertEqual(fresh["recipes"]["A"][0], 123.5)
        self.assertEqual(fresh["rules"], before["rules"])
        self.assertTrue(fresh["modified"])
        self.assertEqual(self.request("reset")["policy"], SPT)
        self.assertEqual(self.request("restore")["policy"], SPT)
        self.assertTrue(self.request("play", seconds=255)["devices"]["PM4"]["is_faulted"])
        other = self.dashboard.request(dict(op="read", session=second["session"]))
        self.assertEqual(other["policy"], DEMO)
        self.assertEqual(other["time"], 0)

    def test_trajectories_and_metrics_match_each_callback(self):
        traces = []
        for name, callback in [(FIFO, fifo), (SPT, spt)]:
            frame = self.request("policy", policy=name)
            for _ in range(10):
                if frame["status"] != "ready":
                    break
                frame = self.request("fast")
            expected = run_episode(RLAdapter(make_env(CASE)), callback, seed=7)
            self.assertEqual(frame["status"], "finished")
            self.assertEqual(frame["metrics"], expected["metrics"])
            traces.append([(b["start"], b["device"]) for b in frame["timeline"] if b["kind"] == "process"])
        self.assertNotEqual(*traces)

    def test_unknown_selection_and_loading_error_preserve_live_run(self):
        self.request("play", seconds=80)
        before = self.request("fault", pm="PM2", failed=True)
        with patch("visualization.strategies.import_module") as load:
            for bad in ("os:system", "../model.onnx", "onnx:unknown", None, [], {}):
                with self.assertRaises(ValueError):
                    self.request("policy", policy=bad)
            load.assert_not_called()
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "invalid.onnx"
            model.write_bytes(b"invalid")
            self.dashboard.strategies = build_strategies(models=[model])
            with self.assertRaisesRegex(ValueError, "ONNX"):
                self.request("policy", policy="onnx:invalid.onnx")
        self.assertEqual(self.request("read"), before)
        self.assertEqual(self.request("policy", policy=DEMO), before)

    def test_trusted_registration_and_default(self):
        spec = f"{__name__}:custom"
        options = build_strategies([spec, spec, SPT])
        self.assertEqual(len(options), 4)
        self.assertIs(options[spec].load(), custom)
        dashboard = Dashboard(Session, policy=spec, strategies=options)
        frame = dashboard.request(dict(op="open"))
        self.assertEqual(frame["policy"], spec)
        self.assertEqual(frame["time"], 0)
        for invalid in ("no_separator", f"{__name__}:CASE", "math:ceil"):
            with self.assertRaises(ValueError):
                build_strategies([invalid])

    def test_discovery_is_lazy_and_hides_absolute_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "normal"
            folder.mkdir()
            model = folder / "model.onnx"
            model.touch()
            (folder / "weights.pt").touch()
            with patch("visualization.onnx_policy.load_policy") as load:
                options = build_strategies(models=[model], model_dir=root)
                frame = Dashboard(Session, strategies=options).request(dict(op="open"))
                load.assert_not_called()
            self.assertEqual([s["id"] for s in frame["strategies"]], [DEMO, FIFO, SPT, "onnx:normal/model.onnx"])
            self.assertNotIn(tmp, str(frame["strategies"]))

    @unittest.skipUnless(runtime_available() and find_spec("onnx"), "需要可选推理依赖")
    def test_real_onnx_selection(self):
        from visualization.test_onnx_policy import make_model

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "example.onnx"
            make_model(model)
            dashboard = Dashboard(Session, strategies=build_strategies(models=[model]))
            opened = dashboard.request(dict(op="open"))
            self.assertTrue(opened["onnx_available"])
            dashboard.request(dict(op="policy", policy="onnx:example.onnx", session=opened["session"]))
            frame = dashboard.request(dict(op="step", session=opened["session"]))
            self.assertEqual(frame["policy"], "onnx:example.onnx")
            self.assertIn("LOAD_LAST", [e["event"] for e in frame["logs"]])
