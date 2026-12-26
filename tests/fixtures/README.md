# 小型契约样本

[v5](v5) 摘自本地训练集的 train_000_base 和 train_000_joint。保留 19 片及配对故障的原值，故障记录逆序以检查按编号和模式关联。见 [加载测试](../test_v5_loader.py)。

[task1_mixed.json](task1_mixed.json) 含两种配方。W01 在 0 秒释放，W02 在 15 秒释放。初始编码 F 应为 `[[1,1,0],[1,0,0]]`。

用于 [test_evaluation.py](../test_evaluation.py) 验证字段、释放时间和进程隔离。测试数据保持小型、可手算、无外部依赖。正式数据划分见[数据规范](../../data/README.md)。

[项目总览](../../README.md) · [协作流程](../../CONTRIBUTING.md)
