# 集束型半导体设备在线动态晶圆调度

**任务二 · 故障续作**　[开发日志、数据转换与 WPH 复核](docs/task2-resume.md) · [故障恢复训练和配对评估](tools/recovery_lab/README.md)。支持从原版 V2 生成独立续作包，旧场景继续使用 restart。详见[续作上限和损片分析](docs/task2-resume-evaluation.md)及[同臂取片保护、实测结果和模型接入](docs/task2-pickup-guard.md)。

ClusterToolScheduling · v0.1.0 · Python 3.12

## 在 AMEC 中直接使用数据集

已用 AMEC `main` 的 `c7211df` 版本联调。先更新 `DES/cluster-tool-scheduling` 子模块到含适配代码的版本，再将 `amec_task1_v2.zip` 解压到 **AMEC 根目录**。数据独立放在 `exp/datasets/`，无需复制旧的 DES 输出目录。使用 AMEC 的 Python 环境，进入 AMEC 根目录检查接入。

```sh
python -B DES/cluster-tool-scheduling/scenarios/check_amec.py --il-dir exp/datasets/task1_v2_il --starts-dir exp/datasets/task1_v2_starts
```

PPO 选择 `--data-dir exp/datasets/task1_v2 --no-online-scenarios`，模仿学习选择 `--data-dir exp/datasets/task1_v2_il --teacher-share 0` 并保留独立长验证集。普通和故障恢复起点从 `exp/datasets/task1_v2_starts` 读取。见[JSON 清单、调用示例、重建与实测](docs/task1-amec.md)。

## 按晶圆片数接入数据集

在 DES 根目录运行。默认演示为 25 片。`--wafer-count N` 接受 1～50 的整数，表示一批投入的总片数，包含接管前已完成或退回的晶圆。

| 输入 | 如何处理片数 |
| --- | --- |
| 只给片数 | 用默认配方和释放时间新建一批。默认设备在内存中选择 25 或 50 片的 FOUP，显式 `--config` 按原容量校验 |
| `run_simulation.py --dataset 目录` | 在指定划分内按实际片数筛选，再按种子抽一批。保留配方、顺序、释放、设备与故障计划 |
| `--scenario 文件` | 核对原始 `batch` 的长度，数量不一致时报错 |

```sh
uv run --locked python run_simulation.py --wafer-count 50
uv run --locked python run_simulation.py --dataset outputs/task1_extra_v2 --split train --wafer-count 50 --seed 0
uv run --locked python run_simulation.py --dataset outputs/task1_pm_v2 --pm-faults --split train --wafer-count 50 --seed 0
uv run --locked python -m visualization --pm-v2 --wafer-count 50
```

后面三条需要 V2 增量包。若使用 AMEC 子模块，两个仿真命令都可用 `--dataset ../../exp/datasets/task1_v2`，保留 `--pm-faults` 选择故障版。没有 `--policy` 时仅返回初始帧。数据集命令的顶层 `sample` 给出配对编号、划分、片数和抽样种子。工作台启动时按片数新建默认配方批次，并在“数据集”页预填“片数”。选中一行再点击“无故障仿真”或“PM 故障仿真”即可打开真实样本。

完整 V2 的 50 片训练数据有 189 对，验证、测试和压力集均无 50 片。要对比四个划分，可以选 25 片。训练时可用 `TrainingEnv(dataset=ds, wafer_count=50)`，也可[导出 AMEC 原生 PPO 可读取的独立训练子集](docs/task1-amec.md#按片数选择训练数据)。匹配不到时不会改写批次或跨划分取样。

## 启动可视化工作台

在仓库根目录执行以下命令。保留终端窗口，浏览器打开 [设备监控](http://127.0.0.1:8765/)，用 Ctrl+C 停止服务。

```sh
uv sync --locked
uv run --locked python -m visualization
```

1. **观察调度。** 默认显示 25 片单配方在第 980 秒的现场。选择算法，点击“运行”“单步”或“快进”。点工艺腔可以改工时、注入或解除手动故障。右上角可导出报告、日志、晶圆履历和甘特图。点击“重置”回到第 0 秒。
2. **对比性能。** 从设备页的“性能上限”进入 [Benchmark](http://127.0.0.1:8765/#benchmark)。以默认无故障批次为例，“理论最短用时”表示这 25 片至少需要 2,537 秒，实际可能更久。“已验证用时”表示已有定时调度方案在仿真中用 2,880 秒完成。可先将 2,880 秒作为本批训练目标。稳态上限为 40 片/小时。切换算法后可比较本页历史。见[性能说明](visualization/USAGE.md#性能上限)。
3. **查阅样本。** 打开[数据集](http://127.0.0.1:8765/#dataset)，点击“训练集”查看[训练集概览](docs/task1-extra-dataset.md#训练集概览)。点“生成算法”→“查看同源四种场景”可对比片数、配比、加工工时与兼容腔，也可导出 JSON 或在新窗口仿真。工作台按需读取 `outputs/v53_study/extra/manifest.csv`，完整增量包有 4,096 个训练、512 个验证和 512 个压力场景。缺本地包时仍可运行默认演示。见[生成器、复现命令和实际数据](docs/task1-extra-dataset.md)。

4. **对照 PM 故障。** 将无故障增量包与[单 PM 故障包](docs/task1-pm-faults.md)按原路径解压到仓库根目录，重启后在同一条样本上分别点“无故障仿真”和“PM 故障仿真”。默认策略下，[第一批的 PM1](http://127.0.0.1:8765/?sample=train_0000_control&pm=1) 在第 45 秒开始加工，第 62 秒停机，第 262 秒恢复。故障时刻固定，换策略可能遇到空腔。将鼠标移到“理论最短用时”可查看这批晶圆的搬运和加工限制，发生故障后只保留无故障参考。

5. **使用单、双 PM 增强包 V2。** 在仓库根目录按原路径解压 `outputs/task1_pm_v2_5632_pairs.zip`，运行 `uv run --locked python -m visualization --pm-v2 --port 8767`，打开[数据集](http://127.0.0.1:8767/#dataset)。分别浏览 4,096 批训练、512 批验证、512 批独立测试和 512 批压力场景。[首个双故障样本](http://127.0.0.1:8767/?sample=train_0000_control&pm=1)在默认策略下第 588 秒中断 PM8、第 709 秒中断 PM7。见[生成与核验](docs/task1-pm-v2.md)。

需要更换端口、从空机开始、指定版本 1 场景或注册可信策略时，可按以下示例启动。使用 8766 端口时对应打开 <http://127.0.0.1:8766/>。另见[完整操作指南](visualization/USAGE.md)和 [ONNX 协议](visualization/ONNX.md)。

```sh
uv run --locked python -m visualization --port 8766 --start 0
uv run --locked python -m visualization --scenario tests/fixtures/task1_mixed.json --policy visualization.baselines:spt
```

第一次计算 WPH 可从 [5 片算例](visualization/USAGE.md#5-片算例)开始。用同一份配方 JSON 和逐片加工记录，手算并行启发式的 15.38 WPH、单片串行 FIFO 的 5.14 WPH 和这批的理论上限 18.91 WPH。

在 [Benchmark 的 50 片算例](http://127.0.0.1:8765/?wafer_count=50#benchmark) 查看机械臂、首道和末道的时间限制及 WPH 换算。点“并行启发式原理”，可调整第 305 秒的示例工时，观察优先级如何改变。详见[调度规则与计算过程](visualization/USAGE.md#并行启发式如何选择动作)及 [V2 数据集的 WPH 统计](docs/task1-pm-v2.md#如何计算数据集的-wph-上限)。

## 接入仿真与策略

**[任务一 DES 正式交接与策略接入](docs/des-handover.md)**　从初始决策帧、条件采样到整批验收。

**[v5 数据加载与设备检查](scenarios/README.md)**　[规则、官方 QA 和覆盖缺口](data/dataset/v5/README.md)。在根目录运行 `uv run --locked python -m scenarios.inspect_v5 --case train_000_joint --mode resume --wait-until 501`。全量数据仅保存在本地，只有仓库样本时追加 `--root tests/fixtures/v5`。

**[代码审查顺序与建议断点](docs/task1-code-review.md)**　先跟踪第 40～45 秒 TMA 向 PM2 放片，再检查双槽并发、故障中断与强化学习适配器。

**调度算法同学请先读[任务一调度算法交接手册](docs/task1-scheduler.md)**。手册包含接入示例、设备与晶圆状态、数值观测、13 个动作、决策时机及故障处理。

**强化学习接入** 请看 [RLAdapter 字段、候选编号与条件掩码](docs/task1-rl-adapter.md)。它封装同一个 `ClusterToolEnv`，适用于任务一标准 18 个资源。原生观测和强化学习编码分别保留，奖励和训练由算法侧负责。

本轮实现[赛题四](https://amec-innov-competition.we-linkin.com/topic.html?id=6acf2f9696119457a634975c)任务一的 SimPy 离散事件仿真系统（DES）。`simulator` 维护唯一时钟、设备、晶圆和交接，`environment` 对外提供同一套控制与观测接口。外部调度方选择动作和决策时刻。可视化工作台复用该环境，算法训练由策略侧负责。

**任务一当前范围** 已按[官方 QA 核对表](docs/task1-qa-gap.md)接入每腔双槽和加工故障回盒重投。调度接口见[控制说明](docs/task1-control.md)。同腔进退混用、LL/TBS 故障处置尚未启用。

## 项目框架

从 [协作指南](CONTRIBUTING.md) 了解分支和评审流程，从 [文档索引](docs/README.md) 进入各专项手册。下图实线表示已有调用，虚线表示后续模块接入方向。

```mermaid
flowchart TD
    S[增量场景生成] --> X[版本 1 样本]
    X --> L[场景加载 make_env]
    D[v5 数据集] --> V[V5Dataset]
    V --> L[场景加载 make_env]
    C[设备配置] --> L
    B[批量评测 benchmark] --> R[run_simulation.py]
    R --> L
    L --> E[ClusterToolEnv]
    R -->|调用 choose| P[策略回调]
    A[基线 / 启发式 / RL] -.-> P
    P -->|候选编号| R
    R --> T[RLAdapter]
    T -->|联合发令| E
    E --> K[SimPy DES]
    K -->|已发生事件与状态| E
    E --> M[指标与日志]
    M --> UI[可视化工作台]
    UI --> T
```

```text
cluster-tool-scheduling/
├── run_simulation.py          单场景运行、联合决策和整批评估
├── configs/                   设备、故障规则和默认批次
├── simulator/                 DES 内核与 devices/ 单体设备
├── environment/               原生观测、动作、日志和指标
├── rl_adapter/                特征编码、候选编号与条件掩码
├── evaluation/                场景加载和多策略评测
├── scenarios/                 v5 加载、设备检查与增量场景生成
├── data/                      dataset/v5 本地数据、清单与核查报告
├── algorithms/                预留策略实现
│   ├── baselines/             基线规则
│   ├── heuristics/            启发式调度
│   └── rl/                    networks/ 网络与 ppo/ 训练
├── models/                    normal、fault 本地检查点
├── visualization/             设备、甘特图、性能上限、日志和数据集浏览
├── outputs/                   本地实验与验收报告
├── tests/                     devices/ 设备测试与 fixtures/ 契约样本
├── docs/                      交接、接口和设计记录
├── .github/                   自动化测试和 PR 模板
├── CONTRIBUTING.md            团队协作流程
└── AGENTS.md                  编程助手工作约定
```

**三个协作接口**　数据负责人按 [场景协议](data/README.md) 提供批次，算法负责人实现 [choose 回调](algorithms/README.md)，评测负责人用 [benchmark](evaluation/README.md) 在同一配置下对比结果。只有 [仿真内核](simulator/README.md) 更新设备，原生策略经 [环境](environment/README.md) 发令，模型可通过 [RL 适配器](rl_adapter/README.md) 交互。

预留目录目前仅提供 README。小型可运行输入见 [测试样本](tests/fixtures/README.md)。[模型目录](models/README.md) 和 [输出目录](outputs/README.md) 仅跟踪说明文件。

## 已确认的工程约定 · TM 提前转向

**取片必须对准。提前空转和预约分别可配置。** 修改 [configs/device_models.json](configs/device_models.json) 的 `TM.empty_rotation` 后新建环境或 reset。缺项或类型错误将报错。可复制整份 JSON 到其他路径，用 `run_simulation.py --config <路径>` 单独比较。`env.get_rules()` 和 `info["rules"]` 提供同一配置的副本。

| 字段 | 当前值 | 行为 |
| --- | --- | --- |
| `status` | `confirmed` | 标记工程约定已确认。此标记不会切换行为 |
| `allow_preposition` | `true` | 可提前转向未就绪的来源口。设为 false 时必须等该口有可取晶圆 |
| `reserve_target` | `false` | 旋转期间不独占目标。设为 true 时从空转开始到结束独占，结束即释放，取片时重新校验 |
| `duration_s` | 10 | 空手换向秒数，与持片旋转 `TM.rotate_s` 独立 |
| `initial_facing` | TMA 朝 LL-A、TMB 朝 TBS-A.IN | 每台机械手配置一个可达初始朝向 |

空手或持片都可由外部调度方提前发出 `ROTATE`。持片时仍须满足可达方向、工艺阶段与配方，允许提前对准尚未空闲的目标。默认旋转不预约端口，转到位后须另外发出 `PICK` 或 `PLACE`。单片回归测试中 TMA 在缓冲期间对准退片口，692 秒结束。仅关闭空手提前转向后，TMA 在 657 秒才开始空转，702 秒结束。

## 从根目录运行

使用 Python 3.12 和 uv，先进入包含本文件的目录。

```sh
uv sync --locked
uv run --locked python run_simulation.py
uv run --locked python -m unittest tests.test_run_simulation tests.test_rl_parity -v
uv run --locked python -m unittest discover -s tests -v
```

默认载入 25 片 single，输出 JSON 初始帧（ready、obs、info）后退出。接入策略后运行 `uv run --locked python run_simulation.py --policy my_policy:choose`，其中 my_policy 是接收方提供的可信 Python 模块。回调 `choose(obs, actor, rows, mask, prefix)` 返回当前头合法候选的整数编号。命令行按事件推进，支持 `--config`、`--seed` 和 `--max-steps`。结束状态为 finished、blocked 或 step_limit。自定义批次和定时决策见 [Python 接口](docs/des-handover.md)。

旧单片入口和 `--compact`、`--json-only` 已移除。使用 `env.get_logs()` 或构造环境时传入 `on_event` 查看事件。固定路线仅用于测试。

## 配置入口

默认使用 [configs/simulation.json](configs/simulation.json)。`device_models` 和 `fault_rules` 的相对路径从入口文件所在目录解析。复制整套配置时可保留原有相对路径。每次 reset 重新加载配置。

| 文件 | 修改内容 |
| --- | --- |
| [simulation.json](configs/simulation.json) | `default_batch` 指定默认配方与释放秒数。显式传入 batch 时沿用调用者的批次 |
| [device_models.json](configs/device_models.json) | 设备参数、进退片接线、工艺配方、初始状态和空手旋转规则 |
| [fault_rules.json](configs/fault_rules.json) | PM 加工故障与清洁故障的处置方式。具体故障发生和恢复时刻仍由独立场景传入 |

`ClusterToolEnv(config=...)`、`ClusterToolSimulator(path=...)` 和 `run_simulation.py --config ...` 也支持独立设备 JSON。旧文件须补齐 `TM.empty_rotation` 和 `PM.residence_limit_s`。若原有 `LL.capacity` 为 1，须改为 2。加工故障策略 `scrap` 须改为 `restart` 或 `resume`。此时使用仓库默认仿真设置和故障配置。设备文件中已有的 PM 故障字段优先于故障配置中的同名字段。

- `FOUP.initial.wafer_ids` 必须是非空列表，元素须是非空、非纯空白且互不重复的字符串。单片填写 `["W01"]`。编号错误会报告字段和从 0 开始的下标。显式 batch 的键使用相同的编号规则。
- `EFEM.initial.load_device`、`unload_device` 分别选择进、退片锁腔，默认依次为 `LL-A`、`LL-B`。互换后即为 B 进 A 出。配置必须指向两只不同锁腔，初始气压和机械手初始朝向独立配置。切换方向不具备同腔进退混用能力。
- [topology.py](simulator/topology.py) 统一定义 PM 工序分组、配方列、锁腔角色和位置顺序。相同设备集合下，调整 JSON 键顺序或站点排列不会改变 W 的位置下标。位置依次为 FOUP、EFEM、TMA、TMB、LL-A、LL-B、按站名排序且每站 IN 在 OUT 前的槽位、PM1～9。候选动作仍按可达端口的配置顺序枚举。

## 设备模型位置

| 文件 | 负责的设备或数据 |
| --- | --- |
| [base.py](simulator/devices/base.py) | 共享时钟、设备状态、SimPy 计时器与失效校验 |
| [foup.py](simulator/devices/foup.py) | FOUP 盒内库存、进退片登记与损坏片分类 |
| [efem.py](simulator/devices/efem.py) | EFEM 与锁腔接口、运输和放片阶段 |
| [ll.py](simulator/devices/ll.py) | LL 双槽锁腔、FIFO 出片与整腔切压 |
| [tm.py](simulator/devices/tm.py) | TM 取放、朝向、旋转时长和预约规则 |
| [tbs.py](simulator/devices/tbs.py) | TBS 站点和 BufferSlot 槽位 |
| [pm.py](simulator/devices/pm.py) | PM 加工、故障、清洁和恢复 |
| [wafer.py](simulator/wafer.py) | Wafer 工艺阶段、位置与质量 |

设备测试可使用下列导入。策略统一使用 `environment.ClusterToolEnv`。

```python
from simulator import ClusterToolSimulator, Action
from simulator.devices import FOUP, EFEM, LL, TM, TBS, BufferSlot, PM, PMState
from simulator.wafer import Wafer, WaferQuality
```

## 框架与分工

先读 [多人协作与扩展指南](CONTRIBUTING.md)。数据、算法和仿真分别在独立分支开发，通过场景 JSON、策略回调和统一结果对接。提交 PR 后由 [GitHub Actions](.github/workflows/tests.yml) 运行回归测试。

从根目录运行 `uv run --locked python run_simulation.py --scenario tests/fixtures/task1_mixed.json` 检查输入。省略 `--scenario` 时保留默认配置。Python 入口 `evaluation.scenario.make_env(scenario=None, *, config=DEFAULT_CONFIG, check_invariants=True)` 返回独立的 ClusterToolEnv。使用 `uv run --locked python -m evaluation.benchmark --help` 查看多场景、多策略评测参数。

| 目录或文件 | 内容 | 当前状态 |
| --- | --- | --- |
| simulator/config.py | 读取仿真入口，解析相对路径与旧设备配置 | 任务一 |
| simulator/devices/、simulator/wafer.py | 设备与晶圆，具体位置见上表 | 任务一 |
| [simulator/simulator.py](simulator/simulator.py) | 设备组合、SimPy 时间推进、同刻结算、故障与自动切压 | 任务一 |
| [simulator/transfer.py](simulator/transfer.py) | 端口预约、交接、放片失败处理 | 任务一 |
| [simulator/actions.py](simulator/actions.py) | 执行器与动作指令 | 任务一 |
| [simulator/topology.py](simulator/topology.py) | 静态可达、进退方向、PM 工序分组 | 任务一 |
| [simulator/constraints.py](simulator/constraints.py) | 按拓扑、工艺与实时条件生成合法动作 | 任务一 |
| [simulator/deadlock.py](simulator/deadlock.py) | 有效事件、可促成交接的转向和资源等待关系 | 任务一 |
| [simulator/invariants.py](simulator/invariants.py) | 晶圆守恒、工艺、时刻、设备占用和预约一致性校验 | 任务一 |
| simulator/events.py、simulator/recorder.py | 事件名称、已发生事件和离腔记录 | 任务一 |
| simulator/faults.py | PM 故障区间校验、到时通知及恢复 | 任务一 |
| environment/env.py | ClusterToolEnv 统一控制与统计入口 | 任务一 |
| environment/action.py | 三个执行器的动作预检查 | 任务一 |
| environment/observation.py | 实时观测 W、P、F、resources、G | 任务一 |
| environment/metrics.py | 完工、WPH、PM 利用率及驻留违规统计 | 任务一 |
| [rl_adapter/](rl_adapter/) | 观测编码、动作行索引、联合掩码、自动等待与区间统计 | 任务一 |
| [environment/event_text.py](environment/event_text.py) | 逐事件中文终端文本，保留模拟时刻精度 | 任务一 |
| tests/ | 设备回归、环境接口、故障及配方单片验收 | 任务一 |
| run_simulation.py | DES 初始观测与策略运行入口 | 任务一 |
| [configs](configs/README.md)、[单体设备](simulator/devices/README.md) | 配置入口和设备职责 | 任务一 |
| [tests](tests/README.md)、[设备测试](tests/devices/README.md) | 回归与验收 | 任务一 |
| [visualization](visualization/README.md) | 设备界面、性能上限、样本浏览与甘特图 | 任务一 |
| [scenarios](scenarios/README.md)、[data](data/README.md) | v5 场景加载、增量生成、数据划分与核查 | 任务一 |
| [基线](algorithms/baselines/README.md)、[启发式](algorithms/heuristics/README.md) | 规则策略与组合调度 | 预留 |
| [强化学习](algorithms/rl/README.md)、[网络](algorithms/rl/networks/README.md)、[PPO](algorithms/rl/ppo/README.md) | 模型与训练 | 预留 |
| [evaluation](evaluation/README.md) | 任务一场景加载、策略隔离和批量评测 | 公共 |
| pyproject.toml、uv.lock、.python-version | 统一 Python 版本与依赖 | 公共 |
| [AGENTS.md](AGENTS.md)、[PR 模板](.github/pull_request_template.md) | 协作规范与评审 | 公共 |

## 强化学习适配层

### 选择训练起点

从 `rl_adapter.training` 导入 `TrainingEnv`，每个采样环境单独创建 `t = TrainingEnv()`。调用 `obs, info = t.reset(...)`，再用 `t.adapter` 选动作、`t.step(selected)` 推进。

| 模式 | 从哪里开始 | 示例 |
| --- | --- | --- |
| `empty` | 从 0 秒空机开始，默认 25 片 | `t.reset(mode="empty")` |
| `expert` | 指定调度算法运行到指定秒数，保留在制片、在途动作和设备计时 | `t.reset(mode="expert", policy="visualization.policy:choose", start_time=980)` |
| `random` | 随机选择训练场景、示范策略与中间决策时刻。默认从 [2,530 个无故障起点](docs/task1-starts.md)抽取一条组合 | `t.reset(mode="random", seed=42)` |

首版故障训练用 `t = TrainingEnv(pm_faults=True)`。三种模式都使用 [PM 训练集](docs/task1-pm-faults.md)的 4,096 批，`random` 在线抽样并预运行。指定 `scenario="train_0000_control"`、`mode="expert"`、`policy="visualization.policy:choose"`、`start_time=62` 可直接接管加工中断现场。接手后勿再调用 `t.adapter.reset()` 或 `run_episode()`，两者都会从 0 秒重开。见[完整接手示例](docs/task1-rl-adapter.md#选择训练起点)和[本地数据包目录](data/dataset/README.md)。

V2 在线预运行改用 `TrainingEnv(dataset="outputs/task1_pm_v2", pm_faults=True)`，上例接管时刻改为 `709`。若已解压 `outputs/task1_recovery_128.zip`，可用 `TrainingEnv(starts="outputs/task1_recovery").reset(mode="random", start_id="train_0000_r04")` 复现第 789 秒两片晶圆都已回盒的现场。正式接管时保留 `TrainingEnv` 实例。见[702 个恢复起点和逐步示范](docs/task1-recovery.md)。

### 直接操作适配器

```python
from environment import ClusterToolEnv
from rl_adapter import RLAdapter

adapter = RLAdapter(ClusterToolEnv(batch={"W01": ("single", 0)}))
obs, info = adapter.reset()
load = next(row for row in info["candidates"]["EFEM"] if row["command"] == ("LOAD", "single"))
obs, _, done, truncated, info = adapter.step({"EFEM": load["candidate_id"]}, next_decision_at=25)
assert obs["time_s"] == 25 and len(obs["W"][0]) == 28
```

候选编号按执行器从 0 编起，每次决策重新获取。用 `get_action_mask()` 查询各头独立掩码，用 `get_conditional_mask(actor, prefix)` 按 EFEM、TMA、TMB 顺序选择，忙碌头跳过。`validate_joint_action(selected)` 可预检。编号版与原生二元组版均以秒指定下一次决策的绝对时刻。默认只在无选择时自动等待，设 `auto_wait=False` 可逐事件调试。默认时间特征除以 300，设 `time_scale_s=1` 可按秒查看。

## 统一接口

业务代码从 environment 导入 ClusterToolEnv。每个实例独享设备、时钟和故障表。策略只读取观测与候选动作，不直接修改设备。

原生 `get_action_requirements()` 与 `get_actions()` 逐项对应，提供实际独占端口与机械工时。`validate_joint_action(actions)` 只读校验原始指令和端口冲突。用 `get_log_size()` 记录本批次下标，`get_logs(start)` 只复制从该下标起的已发生事件。规则副本增加配方顺序 `recipe_ids`、批次顺序 `batch_recipe_ids`、TBS 各槽工时和 TM 动作工时。EFEM 快照新增最近到达端点 `last_reached_port_id` 和当前目标 `target_port_id`。

```python
from environment import ClusterToolEnv

env = ClusterToolEnv(
    recipes={"A": [200, 200, 200, 200, 300, 300, 300, 300, 300]},
    batch={"W01": ("A", 0)},
    faults=[("PM2", 100, 125)],
    check_invariants=True,
)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step({"EFEM": ("LOAD", "A")})
assert info["time"] == 10  # 空 LL-B 完成首次抽真空，EFEM 仍在运输
obs, *_, info = env.step({}, next_decision_at=13.5)
assert obs["devices"]["EFEM"]["state"] == "PLACING"
print(env.get_actions())
```

- recipes 按 PM1～PM9 指定工时，单位秒，0 表示不兼容。batch 按晶圆编号指定配方和最早释放秒数。同类已释放晶圆按输入顺序选取。默认配置为 25 片 single。
- reset 重新初始化。设备模型是确定性的，seed 当前仅用于记录。observe 返回现场观测，未来故障不进入观测。可选 `check_invariants=True` 在同刻事件结算后自动核对现场，默认关闭。也可调用 `env.simulator.validate_state()` 单次检查，异常报告仿真时刻和出错对象。
- get_actions 返回 EFEM、TMA、TMB 的合法候选列表，忙碌时为空。初投用 `LOAD` 加配方，故障重投用 `RELOAD` 加晶圆编号，退片用 `EXIT` 加 None。TM 用 PICK、ROTATE、PLACE。可省略空闲执行器或使用 WAIT。`_LAST`、`_REFILL` 是带切压意图的搬运动作，详见[双槽交接表](docs/task1-control.md#双槽交接)。
- `step(actions, *, next_decision_at=None)` 接收按执行器索引的动作。先按同一快照检查动作及联合预约冲突，全部合法后启动。省略的执行器等待。时间以秒为单位。
- 不传时刻时，抵达下一个有效事件后返回。无后续有效事件且有可行交接或必要转向时，无期限纯等待抛出 ValueError。可以指定有限的返回时刻。
- 指定严格晚于当前时间的绝对时刻，可在两次设备完成之间决策。普通事件照常结算。故障、恢复、驻留判损或批次结束提前返回，下一次调用重新指定时间。
- 返回观测、占位奖励 0.0、批次结束标志、阻塞截断标志和 info。info 含当前 time、实际 dt、reason、候选、规则及 progress。通过 `get_progress()` 可单独查询进展。没有有效事件和可促成交接的动作时，返回 `blocked` 诊断与资源等待关系。此时无期限纯等待返回 `truncated=True`、`dt=0`。诊断不改变合法动作，不决定如何解阻。
- `set_fault("PM2", True)` 手动停机，False 解除手动停机。预设故障用 (PM, 开始秒数, 恢复秒数) 指定，同腔预设区间不可重叠。手动与预设停机重叠时须两者都解除。只接入 PM 故障。先结算同刻到期动作，再处理故障及自动切压。
- `get_wafer_history()` 按晶圆编号返回全批次快照。`entered_at_s` 为首次进片启动，`processing_started_at_s` 为首次 PM 开工，`processing_completed_at_s` 为末道 PM 完工，`returned_at_s` 为良品回盒，`isolated_at_s` 为异常片清退。未发生的时刻为 None。
- `ClusterToolEnv(on_event=回调)` 或 `ClusterToolSimulator(on_event=回调)` 可逐条接收已发生事件的独立字典副本，默认不向终端写入。回调只用于显示或记录，动作决策应等 `step` 结算后再进行。`environment.event_text.format_event(entry)` 可将一条事件转换成中文行。
- `get_logs()` 返回已发生的指令、交接、异常和事件边界。`action_id` 关联发令和到期结果，`batch_completed` 只记录一次。批次结束要求良品回盒、损坏片已清退且本批所有 PM 必要清洁已结束，不等待空锁腔复位。未结束时 `makespan_s` 为 null，全部良品且批次结束后 `all_successful` 为 true。
- `get_metrics()` 中 completed 和 WPH 仅计正常回盒，`damaged_count` 计驻留超时判损，`disposed_count` 计已隔离数。加工故障不会增加这两项或兼容字段 `scrapped_count`。`processing_interruptions` 计加工中断次数，`fault_returns` 计实际故障回盒次数，`pending_reentry_count` 计盒内待重投片数。pm_utilization 按实际加工加实际清洁秒数除以已用时间，排除停机。驻留超时用 residence_violation_count 和 residence_overtime_s，包含仍未出腔的暂计值。

## 状态与仿真假设

W 每行 29 维，仅包括当前盒外且未隔离的晶圆，行顺序与 wafers 一致。wafers 包含编号、位置、质量与损坏原因。devices 提供设备快照，含 TM 朝向、当前目标、空转及持片标记和 PM 健康、故障开始时刻。`reserved` 列出正在被动作独占的端口，预约和物理占用分别统计。例如进片运输途中进片锁腔尚空，已经由 EFEM 预约。P 每类 9 维，recipe_row 关联 W 和 P。F 每类记录待进、已释放待进、正常回盒数。前两项包含已回盒的待重投片，可执行性以 `get_actions()` 为准。resources 含 18 项，G 为总片数、完成比例和已用时间。类别嵌入留给算法层。

[观测模块](environment/observation.py) 的 `encode_wafer(wafer, now, positions, times)` 接收单片快照、当前时刻、位置顺序和 PM1～PM9 的配方工时。默认配置下，返回列表按 Python 下标分为以下几段。

| 下标 | 内容 |
| --- | --- |
| `0:3` | 已完成阶段数的独热编码。完成第一阶段时为 `[0, 1, 0]` |
| `3:22` | 当前位置的独热编码，顺序与 `ClusterToolSimulator.positions` 一致 |
| `22:25` | 就绪等待秒数、驻留剩余秒数、驻留限制是否生效。负余量表示已超时 |
| `25:29` | 第一阶段的最短工时与兼容腔数，再接第二阶段的同两项统计 |

资源编码只在观测层定义。以下顺序对应从 0 开始的状态索引。即使以后调整枚举的声明顺序，也应保持现有编码顺序。

| 资源 | 状态索引对应的顺序 | 返回值 |
| --- | --- | --- |
| EFEM | IDLE、TRANSPORTING、PLACING、UNLOADING、FAULT（预留） | 状态索引、携片标志、整次交接剩余秒数 |
| TM | IDLE、PICKING、ROTATING、PLACING、FAULT（预留） | 状态索引、实际持片标志、动作剩余秒数 |
| PM | IDLE、PROCESSING、AWAITING_PICKUP、CLEANING、PROCESSING_PAUSED（保留）、CLEANING_PAUSED、AWAITING_DISPOSAL（保留）、AWAITING_RETURN（7） | 状态索引、健康标志、剩余工作秒数 |
| LL | 目标为大气或真空 | 目标大气标志、目标真空标志、切压剩余秒数、占用标志 |
| BufferSlot | 通过剩余时间与占用表达 | 缓冲剩余秒数、占用标志 |

`LL.mode` 当前只支持 `dedicated`。每腔两个槽位方向相同，先入先出，单臂逐片交接。A、B 初始均为 ATM。进片锁腔满后抽真空、空后回大气，退片锁腔相反。普通 `LOAD` 在盒内还有待进片时等待第二片，最后一片自动切压。首片可用 `LOAD_LAST` 提前切压。第二片可用 `LOAD_REFILL` 约定真空侧取一片后带余片回气补位。默认接线下空 LL-B 在 0 秒开始抽真空，因此 reset 观测为 PUMPING_DOWN，10 秒到达 VACUUM。EFEM 出发前检查大气态，进片 12+3 秒，退片 5 秒。TM 取、转、放分别为 5、10、5 秒。TBS 每站进退槽在放片完成后独立计时，分别 50、2 秒。FOUP、EFEM、LL、TM、BufferSlot 均预留 FAULT 状态，组合仿真只接收 PM 故障。

PM 在放片完成后自动加工，在取片完成后自动清洁 50 秒。WLC 指 PM 清洁。驻留上限由 `PM.residence_limit_s` 单独设置，默认 30 秒。从加工完成计到取片完成。取片开始清空 `ready_for_pickup_at_s`，取片完成才清空 `residence_deadline_s`。恰好 30 秒离腔合规，仍在腔内则在严格超过上限的首个可表示时刻判损，超时计至实际离腔。

以下为项目工程约定。

- `PM.processing_fault` 默认 `restart` 重做被中断的工序，可改为 `resume` 继续剩余加工秒数。两者均须先实际回 FOUP。故障当刻设置 `return_required`，EFEM 退片完成后才清除。重投片保留中断工序和剩余秒数，直到兼容 PM 重新开工。换腔优先使用其他健康同类 PM，全部停机时等恢复。仅原腔健康时允许清洁完成后返原腔，此项是工程假设。
- `PM.cleaning_fault` 在组合仿真中要求 `resume`，清洁中断后补完剩余时间。`finish_on_recovery` 仅保留在单体 PM 对照测试。完工待取期间故障仍可取片，驻留继续计时。取片时停机且清洁尚未开始，恢复后执行完整清洁。放片结束目标仍故障时机械手继续持片。
- 中断片和驻留超时片均保留物理占用。第一阶段由 TMA 送退片锁腔，第二阶段经 TMB、TBS.OUT 和 TMA 送退片锁腔。EFEM 将前者退回 FOUP 待重投，将超时片送至隔离区。外部调度方仍须下达搬运指令。单片回归测试在加工中断或驻留判损时停止，故障路径由集成测试验证。

## 设备模型调用约定

### 晶圆归属与退片

每个批次只创建一次晶圆对象。设备交接传递同一实例，策略通过 `env.observe()` 读取快照。

| 查看内容 | 设备层入口 | 含义 |
| --- | --- | --- |
| 全批次晶圆 | `simulator.wafers` | 从初始化到批次结束保留所有晶圆，包括在制片、已回盒片和隔离片 |
| 实际库存 | `simulator.foup.resident_wafers` | 仅当前盒内的晶圆，出盒时移除，良品或故障片实际回盒时加入 |
| 退片来源 | `simulator.efem.unload_lock.current_wafer` | 退片锁腔队首的原片，空腔为 `None` |
| 退片途中 | `simulator.efem.current_wafer` | EFEM 正在运送的晶圆，实际位置为 EFEM |

前两项是只读映射，内部的晶圆对象由仿真器更新。FOUP 快照中的 `wafer_ids` 保留初始批次顺序，`resident_wafer_ids` 给出当前库存。FOUP 的 `current_wafer_id` 表示已登记的装卸对象，退片运输期间不计入库存。

策略仍下达 `{"EFEM": ("EXIT", None)}`。退片锁腔恢复大气且有片后，设备层的 `EFEM.start_unload()` 直接接管槽中晶圆。交接模块同刻腾空槽位并保持预约，5 秒后解除预约，良品计入完工，中断片加入待重投库存，损坏片进入隔离区。仅调用单体设备方法时，槽位释放和位置更新仍由调用方协调。

### 时间推进与状态读取

每次 `reset()` 新建一个 SimPy 环境。所有设备以 `env.now` 为唯一时钟，构造时传入同一个 `simpy.Environment`。策略用 `ClusterToolEnv.step`，仿真器测试可用以下方式核对交接过程。

```python
from simulator import ClusterToolSimulator
from simulator.devices import TMState

simulator = ClusterToolSimulator(batch={"W01": ("single", 0)}, auto_cycle=True)
simulator.execute_action("EFEM", "LOAD", "single")
simulator.advance_to(25)
simulator.execute_action("TMA", "PICK", "LL-A")
simulator.advance_to(27.5)
robot = simulator.transfer_modules["TMA"]
assert robot.state is TMState.PICKING
assert robot.target_wafer.wafer_id == "W01" and robot.held_wafer is None
assert robot.remaining_time_s == 2.5
simulator.advance_to_next_event()
assert simulator.now == 30 and robot.held_wafer.wafer_id == "W01"
```

- `ClusterToolSimulator` 和统一环境默认自动切压。只有单独联调时显式传入 `ClusterToolSimulator(auto_cycle=False)` 才能手动调用 `switch_load_lock(device_id)`。
- `advance_to(t)` 结算所有不晚于 t 的事件。`advance_to_next_event()` 跳过过期计时器和内部事件。两者默认不因异常提前停下，在线环境传入 `interruptible=True`。
- `get_next_event_time_s()` 返回依据当前设备、释放及驻留信息能预测的最早时刻，无法预测时返回 `None`。预设故障与恢复时刻不公开，实际返回控制的时间可能更早。
- `get_snapshot()` 是只读查询。组合快照新增 `reserved_slots`、`lock_actions`、`refill_after_pick` 和 `reentry`。LL 的 `current_wafer_id` 表示队首，完整占用见 `devices[腔号]["slots"]`，`occupied_slot_ids` 按出片顺序排列。机械手取片时仅有 `target_wafer_id`，交接完成后才有 `held_wafer_id`。FOUP 的 `current_wafer_id` 标识装卸对象，库存由 `resident_count` 记录。
- 设备状态是各自的枚举。例子中指令为 `PICK`，执行期间状态为 `TMState.PICKING`，成功交接事件为 `pick_completed`。完成日志的 `state` 指刚结束的阶段，快照的 `state` 指当前阶段。故障、库存、晶圆质量独立表示。
- `state_started_at_s` 和 `scheduled_end_at_s` 是绝对时刻。等待外部交接或暂停时后者为 `None`。`state_elapsed_s` 是本次状态已持续时间，`get_total_time_in_state_s(state)` 是该状态累计时间。EFEM 运输时，`scheduled_end_at_s` 指运输结束时刻，`remaining_time_s` 包含后续放片时间。
- 独立设备也需要 SimPy 时钟，完成动作由计时器触发。单体测试若需包含恰好到期的事件，在 `env.run(until=t)` 后继续处理 `env.peek() == t` 的事件。组合仿真请通过仿真器推进，确保同刻故障和切压也已处理。

### 从旧版 DES 迁移到当前 SimPy 接口

下表仅供迁移旧代码时查阅。旧引擎模块已移除，调度策略通过 `ClusterToolEnv` 或 `RLAdapter` 发令。

| 原接口 | 当前接口 |
| --- | --- |
| `Equipment`、`env.machine` | `ClusterToolSimulator`、`env.simulator` |
| `simulator.foup.wafers` | 查询全批次用 `simulator.wafers`，查询盒内库存用 `simulator.foup.resident_wafers` |
| `efem.start_unload(wafer_id)` | `efem.start_unload()`，退片不再指定编号。进片仍用 `efem.start_load(wafer_id)` 选取盒内待进片 |
| FOUP 回盒与清退方法传入 `wafer_id` | `start_return`、`finish_return`、`start_fault_return`、`finish_fault_return`、`start_disposal`、`finish_disposal` 均传入同一 `Wafer` 实例 |
| `simulator.device_models`、`simulator.engine` | 设备见 `simulator.devices`，晶圆见 `simulator.wafer`，主类从 `simulator` 导入 |
| `pm`、`tm`、`ll`、`tbs`、`locks` | `process_modules`、`transfer_modules`、`load_locks`、`buffer_stations`、`reserved_port_ids` |
| `act`、`candidates`、`fault` | `execute_action`、`get_available_actions`、`set_device_fault` |
| `advance(t)`、`advance()`、`finished` | `advance_to(t)`、`advance_to_next_event()`、`is_finished()` |
| 设备 `mode`、独热 `state`、`features()` | 物理状态 `state`，策略特征统一从 `env.observe()` 获取 |
| `state_start_time`、`due`、`state_duration()`、`remaining_time()` | `state_started_at_s`、`scheduled_end_at_s`、`state_elapsed_s`、`remaining_time_s` |
| 晶圆 `wid`、`recipe`、`stage`、`location` | `wafer_id`、`recipe_id`、`completed_stages`、`location_id` |
| 晶圆 `release`、`ready`、`deadline`、`returned` | `release_at_s`、`ready_for_pickup_at_s`、`residence_deadline_s`、`is_returned` |
| 日志 `head`、`device`、`wafer`、`location`、`mode` | `actuator_id`、`device_id`、`wafer_id`、`location_id`、`state` |
| `wlc_count`、`wlc_overtime_s` | `residence_violation_count`、`residence_overtime_s` |
| 旧配置 `PM.wlc_s` | 驻留上限使用 `PM.residence_limit_s`，WLC 清洁另用 `PM.clean_s` |

## 验证范围

### 复查官方示例

在仓库根目录运行 `uv run --locked python -m tests.run_official_examples`。每次在 `outputs/official_examples/` 下新建时间戳目录，保留前次结果。用浏览器打开 `index.html` 可离线对照晶圆的加工、缓冲和清洁时段。事件表支持按片号、设备、事件类别及动作号筛选，点击决策步可在事件和联合指令间切换。也可以在编辑器打开 `mix1/paired/review.txt`，搜索 `[t=40 s]` 核对同一时刻的事件。

| 记录 | 用于核对 |
| --- | --- |
| `inputs.json`、`summary.csv` | 设备、配方、投片设定与每条完整轨迹的实测、手算工期 |
| 每组的 `serial/`、`paired/` | 各一批 25 片。阅读版含 `review.txt`、分列事件 `events.csv`、逐片摘要 `wafers.csv`、三执行器分栏的 `decisions.csv` 和 `metrics.json` |
| 每批的 `raw/` | 原三张 CSV 的完整字段，包括逐事件 JSON、全部晶圆里程碑及返回时可选动作。沿用旧列名的读取程序请在批次目录下增加这一层路径 |
| 每组的 `paths/` | 各种兼容 PM 与 TBS 进退槽的单片组合，四组共 280 条独立运行记录 |
| `timing/` | 首道驻留截止前、恰好截止、刚越界和同刻完工故障的局部轨迹。刚越界时预期判损一次 |

四组主场景按截图的工艺、机械、切压和缓冲时间运行，不注入故障。25 片交替投片和发令时序属于测试设定。双片并行每批跑 12 对加 1 片，轮换兼容腔。混 Run 1、2 测试后进先出，混 Run 3 让每对首片在 TBS 进片缓冲就绪后额外等待 60 秒，以便第二道工序重叠。输出工期仅用于核对这些固定轨迹。

小数工时按输入的十进制秒数计算绝对到期时刻，仍由 SimPy 推进。驻留截止后第一个可表示的时刻即判损。日志中 `cleaning_completed.wafer_id` 为触发本次清洁的离腔片号，清洁期间腔内为空。切压按 `occupied_slots` 关联所有在腔晶圆。

### 其他回归

默认空转配置下，四组赛题配方按 7 种类型分别走单片路径，工期应为两段加工时间之和加 192 秒。[整批验收](tests/test_batch_validation.py)另按每组 25 片跑固定串行轨迹，混合组交替输入 13 片 A 和 12 片 B。四组手算工期分别为 17300、15500、14880、10110 秒，仅用于核对物理时序。另有[双槽交接](tests/test_lock_cycles.py)、[首道故障回盒](tests/test_fault_return.py)、[第二道重投](tests/test_stage_two_reentry.py)、双片并发逆序退片、故障重叠、同刻交接、驻留边界、异常片清退、封闭等待与备选目的地等回归测试。
