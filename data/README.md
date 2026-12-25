# 数据集管理 · 预留

每个批次用版本 1 JSON 表示。参见[有效样本](../tests/fixtures/task1_mixed.json)和[场景加载器](../evaluation/scenario.py)。

| 字段 | 约定 |
| --- | --- |
| version | 整数 1 |
| recipes | 配方名映射到 PM1～9 工时数组，0 表示不兼容 |
| batch | 唯一晶圆编号映射到 [配方名, 最早释放秒数]，保留输入顺序 |
| faults | 可选的 [PM 名, 开始秒, 恢复秒] 数组，仅交给环境 |

按[官方来源](official/README.md)、[训练](train/README.md)、[验证](validation/README.md)、[测试](test/README.md)管理。建议维护版本清单，记录来源、生成参数、校验值与划分。先按来源分组再生成扰动版本，避免跨集合重复。大型原始数据放在团队约定的存储中。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
