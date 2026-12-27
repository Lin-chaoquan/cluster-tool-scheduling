# 数据集管理

[AMEC 交付](../docs/task1-amec.md)采用独立 JSON 数据集。场景、带标签的模仿学习示范和训练起点分别放在 AMEC 的 `exp/datasets/task1_v2`、`task1_v2_il` 和 `task1_v2_starts`。本仓库保留导出器和小型契约测试，完整包按相对路径解压到 AMEC 根目录。

本次 [PM 增强包 V2](../docs/task1-pm-v2.md) 为 5,632 批生产输入分别提供无故障和单、双 PM 故障场景。沿用首版 5,120 批普通输入，另增 512 批独立测试输入。训练、验证、测试与压力集的统计、路径和[恢复示范](../docs/task1-recovery.md)用法见[数据集更新说明](dataset/README.md)。

早期的两个本地版本分别保存，均可通过统一入口创建独立环境。

- [v5](dataset/v5/README.md) 的 pool 和 events 各有三个划分，由 [V5Dataset](../scenarios/README.md) 按编号关联。原始数组不能直接传给 `--scenario`。
- [V5.3 本地重建版](dataset/v53_local/ANALYSIS.md) 按场景和模式拆分文件，配套独立设备配置。适合补测同类腔全停、长批次和逐腔工时差异。接入方式及与 v5 的重复范围见核查报告。

每个批次用版本 1 JSON 表示。参见[有效样本](../tests/fixtures/task1_mixed.json)和[场景加载器](../evaluation/scenario.py)。

| 字段 | 约定 |
| --- | --- |
| version | 整数 1 |
| recipes | 配方名映射到 PM1～9 工时数组，0 表示不兼容 |
| batch | 唯一晶圆编号映射到 [配方名, 最早释放秒数]，保留输入顺序 |
| faults | 可选的 [PM 名, 开始秒, 恢复秒] 数组，仅交给环境 |

按[官方来源](official/README.md)、[训练](train/README.md)、[验证](validation/README.md)、[测试](test/README.md)管理。建议维护版本清单，记录来源、生成参数、校验值与划分。先按来源分组再生成扰动版本，避免跨集合重复。大型原始数据放在团队约定的存储中。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
