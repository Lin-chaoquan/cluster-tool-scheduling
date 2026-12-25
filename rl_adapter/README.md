# 强化学习适配器

`RLAdapter(env)` 复用现有现场，显式 reset 才重建批次。适配器支持任务一标准 18 资源拓扑。

1. [observation.py](observation.py) 根据 [schema.py](schema.py) 编码 W、P、F、G 和资源。W 可为空，跨帧用片号匹配。
2. [action.py](action.py) 生成当帧候选。按 EFEM、TMA、TMB 顺序用 [条件掩码](masks.py) 排除冲突。忙碌头跳过，主动 WAIT 写入前缀。
3. [adapter.py](adapter.py) 接收编号字典，调用 [decision.py](decision.py) 推进并计算区间增量。保留本次掩码、候选和实际 dt。

查看[完整字段表](../docs/task1-rl-adapter.md)。变更编码后运行 `uv run --locked python -m unittest tests.test_rl_adapter tests.test_rl_observation tests.test_rl_parity -v`。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
