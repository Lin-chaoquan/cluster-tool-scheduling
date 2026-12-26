# 任务一可视化工作台

在仓库根目录运行 `uv run --locked python -m visualization`，访问 <http://127.0.0.1:8765/>。从“调度算法”选择并行启发式、FIFO 单片串行或 SPT 短工时优先。用可重复的 `--policy 模块:回调` 注册 Python 策略，用 `--onnx 文件路径` 注册候选打分模型。模型运行命令与特征定义见 [ONNX 协议](ONNX.md)。

设备监控、手动故障、甘特图、Benchmark 和日志均通过[统一环境](../environment/README.md)读取现场或发令。切换算法会从第 0 秒重跑，保留已应用的配方工时，旧运行指标可在本页对比。详见[操作与验收](USAGE.md)。

运行 `uv run --locked python -m unittest discover -s visualization -t . -v` 检查工作台。完整验证模型推理请加上 `--with onnxruntime --with onnx`。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
