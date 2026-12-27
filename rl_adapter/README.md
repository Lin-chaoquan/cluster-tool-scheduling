# 强化学习适配器

按原批次片数抽样可用 `TrainingEnv(dataset=ds, wafer_count=50)`。中途接管可用 `TrainingEnv(starts=目录, wafer_count=50).reset(mode="random")`。两者只在训练记录内筛选，见[片数与训练输入](../docs/task1-amec.md#按片数选择训练数据)。

[AMEC 训练](../docs/task1-amec.md)可传 `TrainingEnv(dataset=AMECDataset(root))`，或在 `starts` 指向含 `manifest.json` 的普通或故障恢复目录。`scenarios.amec_episode.training_episode` 只交接刚取得的现场。先运行 `uv run --locked python -m unittest tests.test_amec tests.test_amec_episode tests.test_start_index -v`。

`RLAdapter(env)` 复用现有现场，显式 reset 才重建批次。适配器支持任务一标准 18 资源拓扑。

1. [observation.py](observation.py) 根据 [schema.py](schema.py) 编码 W、P、F、G 和资源。W 可为空，跨帧用片号匹配。
2. [action.py](action.py) 生成当帧候选。按 EFEM、TMA、TMB 顺序用 [条件掩码](masks.py) 排除冲突。忙碌头跳过，主动 WAIT 写入前缀。
3. [adapter.py](adapter.py) 接收编号字典，调用 [decision.py](decision.py) 推进并计算区间增量。保留本次掩码、候选和实际 dt。
4. [training.py](training.py) 提供 `TrainingEnv` 的 `empty`、`expert`、`random` 三种[训练起点](../docs/task1-rl-adapter.md#选择训练起点)。默认随机回放无故障示范，`TrainingEnv(pm_faults=True)` 在线预运行 PM 场景。用 `uv run --locked python -m unittest tests.test_training tests.test_generate_starts -v` 检查接手与重放。
5. [单、双 PM 增强包](../docs/task1-pm-v2.md)在线训练用 `TrainingEnv(dataset="outputs/task1_pm_v2", pm_faults=True)`。用 `t = TrainingEnv(starts="outputs/task1_recovery")` 和 `t.reset(mode="random")` 抽取[恢复示范起点](../docs/task1-recovery.md)，用 `uv run --locked python -m unittest tests.test_generate_recovery -v` 检查回放。

查看[完整字段表](../docs/task1-rl-adapter.md)。变更编码后运行 `uv run --locked python -m unittest tests.test_rl_adapter tests.test_rl_observation tests.test_rl_parity -v`。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
