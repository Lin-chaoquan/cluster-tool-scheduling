# ClusterToolScheduling

目标是统一设备仿真和在线晶圆调度。代码以秒为单位，设备状态只由 simulator 更新。
任何策略都通过同一个环境执行。禁止泄露未来故障或放宽 WLC 来改善得分。
修改公共接口时同步 README 和测试。区分题面约束与工程假设。
从仓库根目录运行 uv run --locked python -m unittest discover -s tests -v。
当前仅任务一，未经明确要求不填充其他任务目录。

## 多人共同开发

1. 先读 [协作指南](CONTRIBUTING.md)、目标目录 README 和相关 Issue。用 `git status -sb` 检查本地改动，不覆盖同伴工作。预留目录中的 README 描述未来接口，不能据此认定算法已经实现。
2. 新工作从更新后的 main 建立独立的 `feat/<主题>`、`fix/<主题>` 或 `docs/<主题>` 分支。一项行为一个 PR。已经在功能分支上时继续当前工作，不擅自切换或重写他人提交。
3. 数据负责人维护 data、scenarios 和版本化场景，算法负责人维护 algorithms 和模型说明，环境负责人维护 environment、rl_adapter，仿真负责人维护 simulator 与 configs。evaluation、依赖锁和 CI 由相关负责人共同评审。并行改动同一接口前先在 Issue 对齐输入输出、错误行为和兼容计划。
4. 场景用 `evaluation.scenario.make_env` 创建独立环境。策略模块通过 `模块:choose` 加载，用 `python -m evaluation.benchmark` 比较。调整数据或评测协议时同步 tests/test_evaluation.py、样本和对应说明。不要给各算法复制环境或增加特例。
5. 使用 `uv sync --locked` 安装依赖。先跑模块 README 中的测试，再跑全量测试。修改依赖同步 pyproject.toml 和 uv.lock。PR 中列出验收命令、结果及对旧实验的影响。
6. 按路径暂存，检查 `git diff --cached --stat` 和 `git diff --cached --check`。排除本机凭据、权重、大型数据和运行产物。获得推送授权后推送自己的分支，按 PR 模板请求相关同伴评审，核对 regression 结果。冲突时保留双方有效改动并重测，不强推共享分支。

## 任务一 DES 与强化学习接入

先读 [交接手册](docs/des-handover.md) 和 [逐列特征、动作与区间字段](docs/task1-rl-adapter.md)。Python 3.12，在根目录执行 `uv sync --locked`。运行 `uv run --locked python run_simulation.py` 仅输出默认 25 片初始帧。接入可信模块后用 `uv run --locked python run_simulation.py --policy my_policy:choose`。固定路线留在 tests，不引入生产入口。

1. 从 environment 导入 ClusterToolEnv，从 rl_adapter 导入 RLAdapter。每个采样环境单独创建 `env = ClusterToolEnv(recipes=recipes, batch=batch, check_invariants=True)`，也可省略配方和批次使用配置。配方按 PM1～9 给出秒数，0 为不兼容。batch 按片号映射到 (配方, 释放秒)。`a = RLAdapter(env)` 不会重置现场，`obs, info = a.reset(seed=0)` 开启新批次。
2. `env.observe()` 读原生状态，`a.observe()` 读模型编码。W 为在制片数×28，可为空，W_extra 含强退和损坏。P、F 分别为配方数×18、×3，用 recipe_row 关联。读取 resources、ll_slots、G、reentry。跨帧用 wafer_ids 对齐。向量时间默认除以 300，time_s、dt 和决策时刻均用秒。
3. 取 `info["candidates"]`，依 EFEM、TMA、TMB 遍历。忙碌头无候选，跳过。按 `a.get_conditional_mask(actor, selected)` 屏蔽非法行，每头选择一个 candidate_id 写入 selected，含主动 WAIT。独立 action_mask 无法排除联合端口冲突。每步保存实际条件掩码、候选和概率。外部故障或恢复后刷新观测、get_candidates()、get_action_mask() 和 env.get_progress()，重新选择。
4. 可直接用 `from run_simulation import select_actions, run_episode`。回调 `choose(obs, actor, rows, mask, prefix)` 返回合法 Python int。调用 `selected = select_actions(a, obs, info, choose)` 完成选择和 validate_joint_action 预检。用 `obs, _, done, blocked, info = a.step(selected)` 一次发令并推进。原生 env.step 接收动作二元组，适配器接收候选编号，切勿重复发令。ROTATE 仅对准，仍需另发 PICK 或 PLACE。
5. 默认按事件推进，无选择时可自动等待。定时决策给掩码、预检和 step 传相同的 next_decision_at 绝对未来秒数，可能因异常提前返回。按 info["dt"] 与 info["interval"] 计算奖励，内置奖励为 0。候选合法不保证驻留安全，取片完成才解除驻留。加工中断按候选先回盒再 RELOAD。
6. progress.status 为 blocked 时用 a.step({}) 取得受阻诊断并停止。done 后核对 env.get_metrics()["all_successful"]，训练步数上限单独处理。env.get_logs(start)、get_wafer_history()、get_rules() 可用于复核。不得将未来故障、测试固定路线或内部事件队列输入策略。
7. 接口修改先跑 `uv run --locked python -m unittest tests.test_run_simulation tests.test_rl_parity -v`，再跑全量测试。同步交接手册、字段表、README 与回归测试。
