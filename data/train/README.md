# 训练集

[V2](../../docs/task1-pm-v2.md) 的 `outputs/task1_extra_v2/train/` 和 `outputs/task1_pm_v2/train/` 各有 4,096 批，生产输入按编号一一对应。故障版中各 2,048 批单 PM 和双 PM 停机，每次 15–480 秒。在 `outputs/task1_recovery/` 中另有[113 批恢复示范和 702 个训练起点](../../docs/task1-recovery.md)。完整数据不纳入版本控制。

供策略采样与训练统计量拟合。记录批次规模、配方分布、释放时间、故障生成规则及随机种子。并行采样器按清单分配场景，不把故障计划传入策略。遵循[数据协议](../README.md)。

[项目总览](../../README.md) · [协作流程](../../CONTRIBUTING.md)
