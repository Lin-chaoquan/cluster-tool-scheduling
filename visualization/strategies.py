"""工作台策略目录。只有启动者可以注册 Python 回调和本地模型路径。"""
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from inspect import signature
from pathlib import Path

from . import baselines, policy

DEMO = "visualization.policy:choose"
FIFO = "visualization.baselines:fifo"
SPT = "visualization.baselines:spt"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class Strategy:
    title: str
    kind: str
    description: str
    callback: Callable | None = None
    model: Path | None = None

    def load(self):
        if self.model is not None:
            from .onnx_policy import load_policy
            return load_policy(self.model)
        return self.callback

    def describe(self, key):
        return dict(id=key, title=self.title, kind=self.kind, description=self.description)


def _import_callback(spec):
    module, _, name = spec.partition(":")
    if not module or not name or ":" in name:
        raise ValueError("策略须为 模块:回调")
    try:
        callback = getattr(import_module(module), name)
        signature(callback).bind(None, None, None, None, None)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"无法注册 {spec}，应提供 choose(obs, actor, rows, mask, prefix) 回调") from exc
    return callback


def build_strategies(specs=(), models=(), *, model_dir=None):
    """收集可用选项。只列出文件名，到切换时才加载所选 ONNX 模型。"""
    options = {
        DEMO: Strategy("并行启发式", "演示策略",
                       "按下游健康腔数限制在制量，优先退片、重投和临近完工的工艺腔，轮换空闲兼容腔。",
                       policy.choose),
        FIFO: Strategy("FIFO · 单片串行", "规则基线",
                       "一次只投一片。同配方按队列先后，跨配方按候选顺序，选第一个空闲兼容腔。",
                       baselines.fifo),
        SPT: Strategy("SPT · 短工时优先", "规则基线",
                      "最多两片并行。初投按首道最短工时选配方，持片按当前工序工时选腔。",
                      baselines.spt),
    }
    for spec in specs:
        if spec not in options:
            options[spec] = Strategy(spec, "Python 回调", "由启动命令注册的调度回调。", _import_callback(spec))

    paths = set()

    def register(path, name):
        path = path.resolve()
        if path in paths:
            return
        if not path.is_file() or path.suffix.lower() != ".onnx":
            raise ValueError(f"模型须为存在的 .onnx 文件，收到 {name}")
        key = f"onnx:{name}"
        if key in options:
            raise ValueError(f"多个策略使用同一名称 {name}，请区分文件名")
        options[key] = Strategy(name, "ONNX 模型", "按每个候选的模型分数，在合法动作中选择最高分。",
                                model=path)
        paths.add(path)

    if model_dir is not None:
        root = Path(model_dir).resolve()
        for path in sorted(root.rglob("*.onnx")):
            if path.is_file() and path.resolve().is_relative_to(root):
                register(path, path.relative_to(root).as_posix())
    for model in models:
        register(Path(model), Path(model).name)
    return options
