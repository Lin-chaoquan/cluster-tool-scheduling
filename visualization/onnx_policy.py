"""工作台 ONNX 候选打分协议 v1。基础仿真和 Python 策略不需要推理依赖。"""
from importlib.util import find_spec
from math import isfinite
from pathlib import Path

from rl_adapter.action import ACTION_TYPES, TRANSFER_MODES
from rl_adapter.schema import FEATURE_DIMS, RESOURCE_IDS
from simulator.actions import ACTUATOR_IDS

FEATURE_COUNT = 272
PORTS = (*RESOURCE_IDS, "FOUP", "ISOLATED")


def runtime_available():
    """仅探测包，模型被选中时才加载本机推理库。"""
    return all(find_spec(name) is not None for name in ("numpy", "onnxruntime"))


def _hot(value, options):
    return [int(value == name) for name in options]


def candidate_features(obs, actor, rows, mask):
    """训练和推理都可复用的逐候选特征，列顺序见 ONNX.md。"""
    if len(rows) != len(mask) or not any(mask) or any(type(ok) is not bool for ok in mask):
        raise ValueError("ONNX 条件掩码无效或没有可选动作")
    resources = [v for name in RESOURCE_IDS for v in obs["resources"][name]]
    features = []
    for i, (row, legal) in enumerate(zip(rows, mask, strict=True)):
        if row["actuator"] != actor or type(row["candidate_id"]) is not int or row["candidate_id"] != i:
            raise ValueError("ONNX 候选编号或执行器与当前决策不一致")
        w, p, r = row["wafer_row"], row["recipe_row"], row["reentry_row"]
        extra = obs["W_extra"][w] if w is not None else {}
        if r is not None:
            extra = obs["reentry"][r]
        pm = extra.get("interrupted_pm")
        values = [
            *_hot(actor, ACTUATOR_IDS), *_hot(row["action_type"], ACTION_TYPES),
            *_hot(row["transfer_mode"], TRANSFER_MODES), int(legal),
            row["duration_s"] / obs["time_scale_s"], len(obs["W"]),
            *_hot(row["source"], PORTS), *_hot(row["destination"], PORTS),
            *obs["G"],
            *(obs["W"][w] if w is not None else [0] * FEATURE_DIMS["W"]),
            *(obs["P"][p] if p is not None else [0] * FEATURE_DIMS["P"]),
            *(obs["F"][p] if p is not None else [0] * FEATURE_DIMS["F"]),
            int(extra.get("return_required", False)), int(extra.get("is_damaged", False)),
            int(extra.get("is_queue_head", False)), int(r is not None or extra.get("is_reentry", False)),
            extra.get("interrupted_stage") or 0, 0 if pm is None else pm + 1,
            extra.get("remaining_processing", 0), *resources,
        ]
        if len(values) != FEATURE_COUNT:
            raise ValueError("当前 RL 编码与 ONNX 候选协议 v1 不兼容")
        features.append(values)
    return features


def _validate_model(session):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("ONNX 候选打分模型需要一个输入和一个输出")
    x, y = inputs[0], outputs[0]
    if (x.type != "tensor(float)" or len(x.shape) != 2 or isinstance(x.shape[0], int)
            or x.shape[1] != FEATURE_COUNT):
        raise ValueError(f"ONNX 输入须为 float32 [N, {FEATURE_COUNT}]，候选数 N 为动态维")
    if (y.type != "tensor(float)" or not y.shape or isinstance(y.shape[0], int)
            or y.shape[1:] not in ([], [1])):
        raise ValueError("ONNX 输出须为 float32 [N] 或 [N, 1]，每个候选一个分数")
    return x.name, y.name


def _best(scores, mask):
    if len(scores) != len(mask) or not all(isfinite(v) for v in scores):
        raise ValueError("ONNX 分数个数不匹配或包含非有限值")
    return max((i for i, legal in enumerate(mask) if legal), key=scores.__getitem__)


def load_policy(path: Path):
    """只读取启动方指定的单文件模型，返回统一 choose 回调。"""
    path = Path(path)
    if path.suffix.lower() != ".onnx" or not path.is_file():
        raise ValueError("请指定存在的 .onnx 文件")
    try:
        import numpy as np
        import onnxruntime as ort
    except (ImportError, OSError):
        raise ValueError("缺少可用的 ONNX Runtime，请用 uv run --locked --with onnxruntime python -m visualization 启动") from None
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(path.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception:
        raise ValueError(f"ONNX 模型 {path.name} 加载失败，请检查文件、算子和运行时版本") from None
    input_name, output_name = _validate_model(session)

    def choose(obs, actor, rows, mask, prefix):
        # 前序头的预约冲突已在真实条件掩码中处理。每个头重新推理，禁止沿用旧编号。
        features = candidate_features(obs, actor, rows, mask)
        data = np.asarray(features, dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("ONNX 输入特征超出 float32 有限范围")
        try:
            scores, = session.run([output_name], {input_name: data})
        except Exception:
            raise ValueError(f"ONNX 模型 {path.name} 在 {actor} 推理失败，请核对 ONNX.md 的特征协议") from None
        if scores.shape not in ((len(rows),), (len(rows), 1)):
            raise ValueError("ONNX 输出行数与当前候选数不一致")
        return _best(scores.reshape(-1), mask)

    return choose
