# ClusterToolScheduling

目标是统一设备仿真和在线晶圆调度。代码以秒为单位，设备状态只由 simulator 更新。
任何策略都通过同一个环境执行。禁止泄露未来故障或放宽 WLC 来改善得分。
修改公共接口时同步 README 和测试。区分题面约束与工程假设。
从仓库根目录运行 uv run --locked python -m unittest discover -s tests -v。
当前仅任务一，未经明确要求不填充其他任务目录。

## 多人共同开发

1. 先读 [协作指南](CONTRIBUTING.md)、目标目录 README 和相关 Issue。用 `git status -sb` 检查本地改动，不覆盖同伴工作。预留目录中的 README 描述未来接口，不能据此认定算法已经实现。
2. 按仓库负责人的最新要求，本仓库后续工作直接在 `main` 完成，不再建立 `docs/*` 分支。开始时核对分支、远端进度与未提交改动。有其他人正在进行的工作时保留现场，不擅自切换或重写他人提交。
3. 数据负责人维护 data、scenarios 和版本化场景，算法负责人维护 algorithms 和模型说明，环境负责人维护 environment、rl_adapter，仿真负责人维护 simulator 与 configs。evaluation、依赖锁和 CI 由相关负责人共同评审。并行改动同一接口前先在 Issue 对齐输入输出、错误行为和兼容计划。
4. 场景用 `evaluation.scenario.make_env` 创建独立环境。策略模块通过 `模块:choose` 加载，用 `python -m evaluation.benchmark` 比较。调整数据或评测协议时同步 tests/test_evaluation.py、样本和对应说明。不要给各算法复制环境或增加特例。
5. 使用 `uv sync --locked` 安装依赖。先跑模块 README 中的测试，再跑全量测试。修改依赖同步 pyproject.toml 和 uv.lock。PR 中列出验收命令、结果及对旧实验的影响。
6. 按路径暂存，检查 `git diff --cached --stat` 和 `git diff --cached --check`。排除本机凭据、权重、大型数据和运行产物。推送需要单独授权。核对 regression 结果，冲突时保留双方有效改动并重测，不强推共享分支。

## 任务一 AMEC 快速接入

先读算法仓库的 `README.md`、`exp/README.md`、`AMEC/training/ppo_rollout.py` 与 `AMEC/training/behavior_cloning.py`。已核对 AMEC 主分支 `c7211df`。旧 `phase2` 分支布局不同。只更新算法库的 `DES/cluster-tool-scheduling` 到含本适配的代码，外部训练数据独立解压到 **AMEC 根目录**，保留 `exp/datasets/` 结构，勿写进 DES。

- **真实联调**　激活 AMEC 环境，从 AMEC 根目录运行 `python -B DES/cluster-tool-scheduling/scenarios/check_amec.py --il-dir exp/datasets/task1_v2_il --starts-dir exp/datasets/task1_v2_starts`。会用 CPU 检查原生 PPO 采样、恢复和参数更新，抽取四条完整 IL 轨迹做反向传播，核验两个现场。无须训练权重，不改实验目录。
- **PPO**　`python -B -m AMEC.training.train_PPO --data-dir exp/datasets/task1_v2 --no-online-scenarios --device cpu`。训练和验证共用此目录，读取 `train_manifest.json` 和 `validation_manifest.json`。不关闭在线生成时仍从旧生成器抽 1–25 片。固定清单普通和故障各半。
- **行为克隆**　`python -B -m AMEC.training.train_IL train --data-dir exp/datasets/task1_v2_il --validation-dir exp/datasets/long_validation_v1 --teacher-share 0 --device cpu`。仅 IL 包带逐步标签。旧 `train_cases()` 限定 80 个合成样本，不适用 V2。整包训练前先用上面的检查命令评估环境。
- **直接调用**　先 `from AMEC.common.paths import use_des` 并执行 `use_des()`，再从 `scenarios.amec` 导入 `AMECDataset`。`ds = AMECDataset("exp/datasets/task1_v2")`，`ds.ids("train")` 取编号，`ds.make_env("train_0027_vary_pm")` 建独立环境。`TrainingEnv(dataset=ds)` 只用 train。用 `TrainingEnv(starts="exp/datasets/task1_v2_starts/recovery")` 和 `training_episode(t, obs, info)` 接管，禁止再次 reset。完整示例及打包步骤见 [AMEC 接入](docs/task1-amec.md)。
- **回归**　回到 DES 根目录运行 `uv run --locked python -m unittest tests.test_amec tests.test_amec_demos tests.test_amec_episode tests.test_start_index tests.test_evaluation -v` 后跑全量测试。不要把 AMEC、Torch、模型或数据目录加进本项目依赖与版本控制。路径中 `_pm`、未来计划和示范标签只用于离线管理，不得传入在线策略。

## 任务一按片数选批

- 从 DES 根目录运行 `uv run --locked python run_simulation.py --wafer-count 50`。无场景时 `make_env(wafer_count=N)` 用默认配方新建 1～50 片，仅默认设备按 25/50 自动匹配容量。已有 `--scenario` 只做片数核对。原始文件、设备参数、配方和故障表不因筛选而改写。
- AMEC 子模块内用 `python run_simulation.py --dataset ../../exp/datasets/task1_v2 --split train --wafer-count 50 --seed 0`，同种子追加 `--pm-faults` 可对照同批故障版。工作台用 `python -m visualization --dataset ../../exp/datasets/task1_v2 --wafer-count 50`，或在 DES 增量包上用 `--pm-v2 --wafer-count 50`。首页新建默认批次，“数据集”页预填片数，选择真实样本另开仿真。
- `DatasetCatalog.ids(split, wafer_count=N)`、`AMECDataset.ids(split, wafer_count=N, pm_faults=False)` 按原片数筛选。`TrainingEnv(dataset=ds, wafer_count=N)` 只采 train。`TrainingEnv(starts=目录, wafer_count=N)` 用 `reset(mode="random")` 按原批总数筛接管记录。无匹配时编号查询返回空元组，训练拒绝启动。禁止通过截断、复制晶圆或跨划分补齐。50 片仅 train 有，四划分对照可用 25 片。
- AMEC 原生训练用[片数子集导出](docs/task1-amec.md#按片数选择训练数据)及 `--no-online-scenarios`。仅筛 train，完整保留 validation/test/stress，避免移动评测目标。改动先跑 `uv run --locked python -m unittest tests.test_wafer_selection tests.test_amec tests.test_amec_catalog tests.test_evaluation tests.test_run_simulation tests.test_rl_parity -v` 及工作台测试。

## 任务一可视化工作台

在仓库根目录用 Python 3.12 运行 `uv sync --locked`，再运行 `uv run --locked python -m visualization`。终端保持运行，浏览器打开 <http://127.0.0.1:8765/>，用 Ctrl+C 停服务。默认演示 25 片，停在 980 秒。加 `--start 0` 从空机开始，端口占用时用 `--port 8766` 并改访问相同端口。

1. 在“设备监控”选择调度算法，单步、运行或快进。点 PM 查看工时或注入当前故障。切换策略会从 0 秒重跑，先导出需要保留的轨迹。原生版本 1 样本可用 `uv run --locked python -m visualization --scenario tests/fixtures/task1_mixed.json --start 0`。自有策略通过 `--policy 模块:choose` 注册，独立设备文件用 `--config`。
2. 点击“性能上限”进入 Benchmark。“理论最短用时”表示整批至少需要多少秒，实际可能更久。“已验证用时”表示已有方案在相同条件下仿真跑出的成绩。仅在未观察到故障、整批合格且无驻留违规时比较本次用时和理论值。禁止读取未来故障或把展示用估算传给策略。
3. “数据集”按清单浏览 `outputs/v53_study/extra`。点击“训练集”查看批次大小、配方组合和工时差异。点“生成算法”→“查看同源四种场景”比较变体。默认目录下另有 `outputs/task1_pm_faults` 时，在同一条样本点“无故障仿真”和“PM 故障仿真”独立运行。自定义路径用 `--dataset 目录 --pm-dataset 配对目录`。预览和导出只显示无故障输入。悬停或聚焦“理论最短用时”查看计算方法。见[生成算法](docs/task1-extra-dataset.md)与[故障核验](docs/task1-pm-faults.md)。
4. 改动工作台先运行 `uv run --locked python -m unittest discover -s visualization -t . -v`，再跑全量回归。操作、模型接入与导出见[工作台说明](visualization/USAGE.md)。

使用 [V2 单、双 PM 包](docs/task1-pm-v2.md)时，在仓库根目录按原路径解压 `outputs/task1_pm_v2_5632_pairs.zip`，运行 `uv run --locked python -m visualization --pm-v2 --port 8767`。打开[数据集](http://127.0.0.1:8767/#dataset)，筛选训练、验证、测试或压力场景，对照两种仿真。用 `uv run --locked python -m scenarios.audit_pm_v2` 复核两包。只用 train 训练，validation 选型，策略冻结后再评测 test 和 stress。一个评测来源包含四个相关变体。

## 任务一训练起点

从 `rl_adapter.training` 导入 `TrainingEnv`，每个采样器独立创建 `t = TrainingEnv()`。使用 `obs, info = t.reset(...)` 选择一种模式。

| 模式 | 接手规则 |
| --- | --- |
| `empty` | 从空机 0 秒开始。`t.reset()` 默认使用 25 片演示批次 |
| `expert` | 指定可信策略和绝对秒数，如 `t.reset(mode="expert", scenario="train_0000_control", policy="visualization.policy:choose", start_time=62)`。保留正在进行的动作、清洁和驻留计时 |
| `random` | `t.reset(mode="random", seed=42)` 抽取训练场景、示范策略和中间决策点。默认回放 `outputs/task1_starts` 的已核验组合，指定 `start_id` 可精确复现。设置 `dataset` 或 `pm_faults=True` 时从 train 在线抽取场景、策略并预运行到随机决策点 |

首版 PM 故障训练用 `TrainingEnv(pm_faults=True)`。仅在仿真器中装载故障计划，禁止将清单、故障时刻、未来恢复、示范动作或场景编号传给策略。接手后用 `a = t.adapter` 选择动作，`t.step(selected)` 推进。不要再调用 `a.reset()` 或 `run_episode()`。只累计接手后的奖励，按 `t.initial_metrics` 区分原有损坏和新增损坏。见[训练接手](docs/task1-rl-adapter.md#选择训练起点)。改动后先运行 `uv run --locked python -m unittest tests.test_training tests.test_generate_starts tests.test_generate_pm_faults -v`。

V2 故障训练用 `TrainingEnv(dataset="outputs/task1_pm_v2", pm_faults=True)`，普通对照用 `TrainingEnv(dataset="outputs/task1_extra_v2")`。解压 [恢复示范](docs/task1-recovery.md)后，`t = TrainingEnv(starts="outputs/task1_recovery")` 配合 `t.reset(mode="random", start_id="train_0000_r01")` 从第 588 秒接管。省略编号可随机抽取。改动 V2 后加跑 `uv run --locked python -m unittest tests.test_generate_extra_v2 tests.test_generate_pm_v2 tests.test_audit_pm_v2 tests.test_generate_recovery -v`。

## 任务一 DES 与强化学习接入

先读 [交接手册](docs/des-handover.md) 和 [逐列特征、动作与区间字段](docs/task1-rl-adapter.md)。Python 3.12，在根目录执行 `uv sync --locked`。运行 `uv run --locked python run_simulation.py` 仅输出默认 25 片初始帧。接入可信模块后用 `uv run --locked python run_simulation.py --policy my_policy:choose`。固定路线留在 tests，不引入生产入口。

1. 从 environment 导入 ClusterToolEnv，从 rl_adapter 导入 RLAdapter。每个采样环境单独创建 `env = ClusterToolEnv(recipes=recipes, batch=batch, check_invariants=True)`，也可省略配方和批次使用配置。配方按 PM1～9 给出秒数，0 为不兼容。batch 按片号映射到 (配方, 释放秒)。`a = RLAdapter(env)` 不会重置现场，`obs, info = a.reset(seed=0)` 开启新批次。
2. `env.observe()` 读原生状态，`a.observe()` 读模型编码。W 为在制片数×28，可为空，W_extra 含强退和损坏。P、F 分别为配方数×18、×3，用 recipe_row 关联。读取 resources、ll_slots、G、reentry。跨帧用 wafer_ids 对齐。向量时间默认除以 300，time_s、dt 和决策时刻均用秒。
3. 取 `info["candidates"]`，依 EFEM、TMA、TMB 遍历。忙碌头无候选，跳过。按 `a.get_conditional_mask(actor, selected)` 屏蔽非法行，每头选择一个 candidate_id 写入 selected，含主动 WAIT。独立 action_mask 无法排除联合端口冲突。每步保存实际条件掩码、候选和概率。外部故障或恢复后刷新观测、get_candidates()、get_action_mask() 和 env.get_progress()，重新选择。
4. 可直接用 `from run_simulation import select_actions, run_episode`。回调 `choose(obs, actor, rows, mask, prefix)` 返回合法 Python int。调用 `selected = select_actions(a, obs, info, choose)` 完成选择和 validate_joint_action 预检。用 `obs, _, done, blocked, info = a.step(selected)` 一次发令并推进。原生 env.step 接收动作二元组，适配器接收候选编号，切勿重复发令。ROTATE 仅对准，仍需另发 PICK 或 PLACE。
5. 默认按事件推进，无选择时可自动等待。定时决策给掩码、预检和 step 传相同的 next_decision_at 绝对未来秒数，可能因异常提前返回。按 info["dt"] 与 info["interval"] 计算奖励，内置奖励为 0。候选合法不保证驻留安全，取片完成才解除驻留。加工中断按候选先回盒再 RELOAD。
6. progress.status 为 blocked 时用 a.step({}) 取得受阻诊断并停止。done 后核对 env.get_metrics()["all_successful"]，训练步数上限单独处理。env.get_logs(start)、get_wafer_history()、get_rules() 可用于复核。不得将未来故障、测试固定路线或内部事件队列输入策略。
7. 接口修改先跑 `uv run --locked python -m unittest tests.test_run_simulation tests.test_rl_parity -v`，再跑全量测试。同步交接手册、字段表、README 与回归测试。
