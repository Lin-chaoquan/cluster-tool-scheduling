"""ONNX 特征和边界测试，额外安装 onnx 与 onnxruntime 时使用真实 CPU 推理。"""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import select_actions
from visualization.onnx_policy import (
    FEATURE_COUNT, _best, _validate_model, candidate_features, load_policy, runtime_available,
)


def make_model(path, *, width=FEATURE_COUNT):
    """在临时目录生成线性打分图。只用作协议测试。"""
    from onnx import TensorProto, helper, save

    weights = [0.0] * width
    weights[3] = weights[11] = 1.0  # LOAD + LAST
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "weights"], ["scores"])],
        "test_scorer",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["N", width])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", 1])],
        [helper.make_tensor("weights", TensorProto.FLOAT, [width, 1], weights)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    save(model, path)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.adapter = RLAdapter(make_env())
        self.obs, self.info = self.adapter.reset()
        self.rows = self.info["candidates"]["EFEM"]
        self.mask = self.adapter.get_conditional_mask("EFEM", {})

    def test_layout_and_real_candidate_rows(self):
        features = candidate_features(self.obs, "EFEM", self.rows, self.mask)
        self.assertEqual(len(features), len(self.rows))
        i = next(i for i, row in enumerate(self.rows) if row["command"][0] == "LOAD_LAST")
        vector = features[i]
        self.assertEqual(len(vector), 272)
        self.assertEqual(vector[:3], [1, 0, 0])
        self.assertEqual(vector[3:10], [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(vector[10:16], [0, 1, 0, 1, 15 / 300, 0])
        self.assertEqual(vector[16:36].index(1), 18)  # FOUP
        self.assertEqual(vector[36:56].index(1), 9)  # LL-A
        self.assertEqual(vector[56:59], self.obs["G"])
        self.assertEqual(vector[59:87], [0] * 28)
        self.assertEqual(vector[87:105], self.obs["P"][0])
        self.assertEqual(vector[105:108], [25, 25, 0])
        self.assertEqual(vector[115:123], self.obs["resources"]["PM1"])
        self.assertEqual(vector[261:272], self.obs["resources"]["EFEM"])

    def test_mask_id_and_scores(self):
        for invalid in ([], [False] * len(self.rows), [1] * len(self.rows)):
            with self.assertRaises(ValueError):
                candidate_features(self.obs, "EFEM", self.rows, invalid)
        for bad_id in (-1, False, len(self.rows)):
            bad_rows = [dict(self.rows[0], candidate_id=bad_id), *self.rows[1:]]
            with self.assertRaises(ValueError):
                candidate_features(self.obs, "EFEM", bad_rows, self.mask)
        self.assertEqual(_best([99, 4, 4], [False, True, True]), 1)
        for scores in ([0], [1, 2, 3], [float("nan"), 0], [0, float("-inf")]):
            with self.assertRaises(ValueError):
                _best(scores, [True, True])

    def test_reject_invalid_tensor_signatures(self):
        x = SimpleNamespace(name="x", type="tensor(float)", shape=["N", FEATURE_COUNT])
        y = SimpleNamespace(name="y", type="tensor(float)", shape=[None])
        model = SimpleNamespace(get_inputs=lambda: [x], get_outputs=lambda: [y])
        self.assertEqual(_validate_model(model), ("x", "y"))
        for shape in ([], [3], ["N", 2], ["N", 1, 1]):
            y.shape = shape
            with self.assertRaises(ValueError):
                _validate_model(model)
        y.shape = ["N", 1]
        x.shape = [25, FEATURE_COUNT]
        with self.assertRaises(ValueError):
            _validate_model(model)

    def test_missing_runtime_reports_actionable_error(self):
        with TemporaryDirectory() as folder, patch.dict("sys.modules", {"numpy": None, "onnxruntime": None}):
            model = Path(folder) / "missing-runtime.onnx"
            model.touch()
            with self.assertRaisesRegex(ValueError, "--with onnxruntime"):
                load_policy(model)


@unittest.skipUnless(runtime_available() and find_spec("onnx"), "可选 ONNX 推理测试依赖未加载")
class RuntimeTests(unittest.TestCase):
    def test_real_model_controls_decision_and_obeys_conditional_mask(self):
        with TemporaryDirectory() as folder:
            model = Path(folder) / "linear.onnx"
            make_model(model)
            policy = load_policy(model)
            adapter = RLAdapter(make_env())
            obs, info = adapter.reset()
            selected = select_actions(adapter, obs, info, policy)
            rows = info["candidates"]["EFEM"]
            self.assertIs(type(selected["EFEM"]), int)
            self.assertEqual(rows[selected["EFEM"]]["command"][0], "LOAD_LAST")
            mask = [row["action_type"] == "WAIT" for row in rows]
            self.assertEqual(rows[policy(obs, "EFEM", rows, mask, {})]["action_type"], "WAIT")
            adapter.step(selected)
            self.assertTrue(any(e["event"] == "LOAD_LAST" for e in adapter.env.get_logs()))

    def test_bad_model_and_incompatible_features(self):
        with TemporaryDirectory() as folder:
            model = Path(folder) / "bad.onnx"
            model.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "加载失败") as caught:
                load_policy(model)
            self.assertNotIn(folder, str(caught.exception))
            make_model(model, width=FEATURE_COUNT - 1)
            with self.assertRaisesRegex(ValueError, "272"):
                load_policy(model)
