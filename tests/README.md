# 回归与验收

[v5 加载测试](test_v5_loader.py) 使用两条训练记录。另可用本地数据运行 `uv run --locked python -m tests.check_v5`，批量验收结果的适用范围见[数据核查](../data/dataset/v5/README.md)。

从根目录运行 `uv run --locked python -m unittest discover -s tests -v`。新增测试按 test_*.py 命名，使用独立环境和临时输出目录。

- [设备语义](devices/README.md) 和 [单片路径](single_path.py) 复核机械时序。固定路线仅用于测试。
- [双片路径](paired_path.py) 与 [原生和 RL 对照](test_rl_parity.py) 检查相同发令下的状态、日志和工期。
- [评测测试](test_evaluation.py) 使用[小型样本](fixtures/README.md) 验证场景与进程隔离。

从根目录运行 `uv run --locked python -m tests.run_official_examples` 可在 outputs/official_examples 生成离线复核报告。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
