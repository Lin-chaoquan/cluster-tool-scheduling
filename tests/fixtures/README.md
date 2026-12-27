# 小型契约样本

[v5](v5) 摘自本地训练集的 train_000_base 和 train_000_joint。保留 19 片及配对故障的原值，故障记录逆序以检查按编号和模式关联。见 [加载测试](../test_v5_loader.py)。

[task1_mixed.json](task1_mixed.json) 含两种配方。W01 在 0 秒释放，W02 在 15 秒释放。初始编码 F 应为 `[[1,1,0],[1,0,0]]`。

[task1_pm_fault.json](task1_pm_fault.json) 从[单 PM 故障包](../../docs/task1-pm-faults.md)的 `train_0000_control` 保留 W01 一片，沿用原配方和故障区间。按测试中的发令时序，W01 在第 45 秒进入 PM1 加工 67 秒，第 62 秒加工中断，尚余 50 秒。第 97 秒实际回盒后才可重投。PM1 第 262 秒恢复，再执行 50 秒清洁。改变调度策略会改变实际命中情况。

[task1_two_pm_faults.json](task1_two_pm_faults.json) 是[双 PM 停机](../../docs/task1-pm-v2.md)的小批次回归。参考规则在第 45、85 秒将 W01、W02 送入 PM1、PM2 加工，每片需 100 秒。第 95 秒 PM1 停机 300 秒，第 135 秒 PM2 停机 15 秒。两次中断均发生在加工到一半时，两个腔按相反顺序恢复。

用于 [test_evaluation.py](../test_evaluation.py) 验证字段、释放时间和进程隔离。测试数据保持小型、可手算、无外部依赖。正式数据划分见[数据规范](../../data/README.md)。

[项目总览](../../README.md) · [协作流程](../../CONTRIBUTING.md)
