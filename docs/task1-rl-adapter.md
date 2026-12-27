# 任务一 · 强化学习适配器接入说明

`RLAdapter` 将 [统一环境](task1-scheduler.md) 的现场转换为可供三动作头使用的特征、索引和掩码。设备、晶圆及 SimPy 时钟都由原环境维护。适配器可以接管一个运行中的实例，只有显式 `reset()` 会重建现场。网络、采样、奖励权重及训练由算法侧实现。

## 1　运行一次联合决策

在仓库根目录使用 `uv run --locked python` 运行。下例显式选取发令组合，演示候选与掩码的用法。各头所选行号在一次 `step` 中同时生效。若使用自动采样，应按当时的条件掩码采样并保存实际掩码。

```python
from environment import ClusterToolEnv
from rl_adapter import RLAdapter

env = ClusterToolEnv(batch={"W01": ("single", 0), "W02": ("single", 0)},
                     check_invariants=True)
adapter = RLAdapter(env, time_scale_s=300, auto_wait=True)
obs, info = adapter.reset(seed=0)
assert not obs["W"] and obs["F"] == [[2, 2, 0]]

wanted = {"EFEM": ("LOAD_LAST", "single"),
          "TMA": ("WAIT", None),
          "TMB": ("ROTATE", "TBS-B.IN")}
selected = {}
for actor in ("EFEM", "TMA", "TMB"):
    rows = info["candidates"][actor]
    if not rows:
        continue
    mask = adapter.get_conditional_mask(actor, selected, next_decision_at=25)
    selected[actor] = next(row["candidate_id"] for row, ok in zip(rows, mask)
                           if ok and row["command"] == wanted[actor])

adapter.validate_joint_action(selected, next_decision_at=25)
obs, reward, done, truncated, info = adapter.step(selected, next_decision_at=25)
assert info["time"] == 25 and info["dt"] == 25
assert obs["wafer_ids"] == ("W01",) and len(obs["W"][0]) == 28
assert obs["ll_slots"]["LL-A"]["fifo"] == (0,)
assert any(c["command"] == ("PICK", "LL-A") for c in info["candidates"]["TMA"])
```

第 25 秒 W01 已到真空侧，W02 仍在 FOUP。默认朝向下 TMA 可以取片。单片提前发运通过 `LOAD_LAST` 指定，切压由设备交接触发。

### 选择训练起点

`TrainingEnv(dataset=ds, wafer_count=50)` 在原始 50 片的训练批次中随机抽样，指定场景时核对片数。`TrainingEnv(starts=目录, wafer_count=50)` 用 `reset(mode="random")` 筛选原批次共 50 片的起点。未传数据源时 `TrainingEnv(wafer_count=50).reset()` 新建默认配方批次。`wafer_count` 是环境初始化条件，观测、动作、掩码和时间列均保持原定义。接管时不能用 `W` 行数或盒内余量推断整批片数，可核对 `t.initial_metrics["total"]`。见[数据抽样和原生 PPO 子集](task1-amec.md#按片数选择训练数据)。

[AMEC 独立包](task1-amec.md)支持 `TrainingEnv(dataset=AMECDataset(root))` 和 JSON 起点清单。用 `training_episode(t, obs, info)` 接管刚取得的现场，转向标记从已发生的日志恢复。接管后交给 `ep.collect` 独占推进。`ep.initial_metrics` 为接管时全批累计值，`delta_faults`、`delta_processing_interruptions` 和 `delta_fault_returns` 为本段新增值。

[TrainingEnv](../rl_adapter/training.py) 在一次 `reset` 中完成新建、预运行和接手。它保留加工进度、在途动作、清洁、退片和驻留计时。策略只接收当前可见信息。下面的示例使用[单 PM 故障包](task1-pm-faults.md)，从仓库根目录运行。

```python
from rl_adapter.training import TrainingEnv
from run_simulation import select_actions
from visualization.policy import choose

t = TrainingEnv(pm_faults=True)
obs, info = t.reset(mode="expert", scenario="train_0000_control",
                    policy=choose, start_time=62)
assert t.start_time_s == 62
assert t.initial_metrics["processing_interruptions"] == 1
selected = select_actions(t.adapter, obs, info, choose)  # 此处可替换为学习策略
obs, _, done, blocked, info = t.step(selected)
assert info["dt"] == info["time"] - 62
```

在这批 16 片中，参考策略将 W01 送入 PM1，第 45 秒开工。第 62 秒加工中断，剩余工时 50 秒。接手时必须按候选安排退片，先回盒才可重投。重投执行所选加工腔完整工时。若想用仓库内的单片样本试跑，可改用 `TrainingEnv()` 和 `scenario="tests/fixtures/task1_pm_fault.json"`。

| 模式 | `reset` 参数及接手规则 |
| --- | --- |
| `empty` | `t.reset()` 从 0 秒开始。默认 25 片，清单模式下可指定 `scenario` 为训练场景编号，省略时随机抽一批 |
| `expert` | 传入可信五参数回调或 `policy="visualization.policy:choose"`，以及非负、有限的 `start_time` 绝对秒数。可停在两个事件之间，例如 61.75 秒。接手时可对闲置头做一次定时决策，忙碌头继续原动作 |
| `random` | `t.reset(mode="random", seed=42)` 可复现抽样。省略 `seed` 时沿用采样器的随机序列。随机策略本身如有可变状态或独立随机数，须单独管理 |

**两种随机来源**

1. `TrainingEnv()` 默认从 `outputs/task1_starts` 的 [2,530 个起点](task1-starts.md)均匀抽一行，场景、示范策略和时刻已配套。可改用 `TrainingEnv(starts=目录)`。给 `reset(mode="random", start_id="train_3642_05")` 可复现第 1,179 秒、4 片良品已回盒、7 片在制的现场。此时 `t.start_id` 标识该行。回放使用示范原种子，只执行已发生的动作，不加载清单中的策略模块。
2. `TrainingEnv(pm_faults=True)` 从 `outputs/task1_pm_faults` 在线抽样。`TrainingEnv(dataset="outputs/v53_study/extra")` 则对无故障包在线抽样。可同时给 `pm_faults=True` 和自定义 `dataset` 指向其他同格式故障目录。只抽 train，均匀选择批次和预运行策略，再从 1–128 中均匀抽取预运行步数，达到后取第一个有在制片和实际操作可选的决策点。策略默认从 `visualization.policy:choose` 和 `visualization.baselines:spt` 中抽取，可用 `policies=(choose,)` 指定。故障按仿真时钟发生，接手时可能尚未发生、正在处理或已恢复。抽样不查看未来故障或完工成绩。

**单、双 PM 增强包**　在线抽样用 `TrainingEnv(dataset="outputs/task1_pm_v2", pm_faults=True)`。用[双故障样本](task1-pm-v2.md)接管时，将上例时刻改为 709 秒。使用 `TrainingEnv(dataset="outputs/task1_extra_v2")` 可从空机跑同批普通版。两者均只从 train 取样。验证、测试和压力场景留给独立评估。

针对退片、回盒和重投，可从[已核验的恢复示范](task1-recovery.md)恢复现场。以下是第二片刚回盒的决策点，省略 `start_id` 时从 702 个训练起点中随机选一个。清单字段、阶段名和后续动作均不得作为在线输入。

```python
t = TrainingEnv(starts="outputs/task1_recovery")
obs, info = t.reset(mode="random", start_id="train_0000_r04")
assert info["time"] == 789 and set(obs["reentry_ids"]) == {"W04", "W05"}
```

**输入与计分**　不指定在线目录时，`empty` 和 `expert` 支持默认演示批次、无故障增量包中的 train 编号，或自行提供版本 1 字典或文件和可选 `config`。自备场景由调用方隔离训练和评估数据。清单模式只接受 train 编号及配套配置。到达目标前已经完工、受阻或超过 10,000 步会报错，保留上次成功接手的环境。

每次成功初始化后重新取 `t.adapter`。初始 `info` 仅有 `time`、`seed`、`rules`、`progress`、`candidates` 和 `action_mask`。不要再调用 `t.adapter.reset()` 或 `run_episode()`，否则将重开整批。奖励只用接手后每步的 `dt`、`interval`。统计新增损坏或中断时扣除 `t.initial_metrics` 中已有的数量。完工后按 `makespan_s - t.start_time_s` 计算剩余用时，并单独检查全批良品、驻留和受阻。场景编号、起点编号、历史记录和未来计划均不得传入模型。

## 2　状态与行号

使用 [v5 批次](../scenarios/README.md) 时，下面字段和掩码不变。例如 `train_000_joint` 初始 F 为 `[[9,9,0],[10,10,0]]`。设备配置可在 `info["rules"]` 中核对，LL 的 switch_s 可为统一秒数、按压力变化或按腔的映射。LL 特征仍记录实际剩余切压时间。不要把样本编号、运行模式或预设故障表拼入模型输入。

依据为方案 v0 第 2、4 节、[官方 QA 核对表](task1-qa-gap.md)和已确认的建模约定。当前编码适用于两道工序、9 台 PM、2 个专用双槽 LL、4 个独立 TBS 槽和 3 个执行器。配置可以互换两个 LL 的角色。非标准资源集合会明确报错，原生环境的拓扑配置能力保留。

`adapter.observe()` 随时读取当前编码。行号从 0 开始，下标切片右端不含。返回普通 Python 字典、列表和元组，无需 PyTorch。特征向量内时间除以 `time_scale_s`，工程默认值 300。取 1 可直接查看秒数。所有带 `_s` 的字段、`info["time"]`、`info["dt"]` 和 `next_decision_at` 始终以秒为单位。归一化不截断超时负值。

| 观测键 | 形状或含义 |
| --- | --- |
| `W` | 在制片数 N × 28。片在 EFEM 启动进片时加入，在实际回盒或隔离时移除。没有在制片时返回空列表 |
| `W_extra` | 与 W 逐行对应。含强退 `return_required`、损坏 `is_damaged`、队首 `is_queue_head`、重投在途 `is_reentry` 和中断详情 |
| `P` | 本批次配方数 K × 18。首道 4 个工时、4 个兼容位，末道 5 个工时、5 个兼容位。正工时代表兼容 |
| `F` | K × 3。待进数、其中已释放数、良品回盒数。前两项含已回盒待重投片 |
| `recipe_row` | `P[recipe_row[i]]` 与 `F[recipe_row[i]]` 关联第 i 行 W。仅保留本批次实际使用的配方，按原配方表排序，整轮不变 |
| `resources` | 按资源名称查询向量，长度因设备类型而异。拼接资源前由模型分别投影 |
| `G` | 批次总片数、良品回盒比例、归一化后的当前时间 |
| `ll_slots` | 每个锁腔的 `slots` 为物理槽号到 W 行的映射，空槽为 None。`fifo` 是取片顺序对应的 W 行，`reserved_slot_id` 是实际交接预约槽 |
| `reentry` | 仅含已物理回盒的待重投片。每行给出 `recipe_row`、中断详情和 `can_reload`。实际能否立即重投取决于该时刻 EFEM 候选 |
| `wafer_ids`、`recipe_ids`、`resource_ids`、`reentry_ids` | 分别对应 W、P 和 F、资源、重投表。编号仅供关联与调试，跨决策按片号匹配。W 和重投表的行号可变 |
| `time_s`、`time_scale_s` | 原始仿真时刻与缩放尺度 |

中断详情含原工序号 `interrupted_stage`（1 或 2）、原 PM 资源行 `interrupted_pm`、有效剩余秒数 `remaining_processing_s` 和归一值 `remaining_processing`。无中断时前三者为 None，归一值为 0。故障片回到 FOUP 时清除强退标志，在重投工序真正开工时清除中断详情。算法应同时读取 F 和重投表，不能把重投片重复加入库存。

### W 的 28 列

| 切片 | 特征 |
| --- | --- |
| `0:3` | 已完成 0、1、2 道工序的独热编码 |
| `3:21` | 实际位置独热编码，顺序与 `resource_ids` 相同 |
| `21:24` | 就绪等待、剩余驻留、驻留激活标志。开始取片停止等待，取片完成解除驻留 |
| `24:26`、`26:28` | 分别为两道工序的最短工时与兼容 PM 数，已完成的工序两列清零 |

LL 内两片在出片侧压力就绪时同时起算等待，实际只能取出队首。PM 的驻留从加工完成到实际离腔，默认上限 30 秒。已对准时最晚可在完工后 25 秒启动 5 秒的取片。候选合法仍可能超时。

### 18 个资源

位置依次为 PM1～9、LL-A、LL-B、TBS-A.IN、TBS-A.OUT、TBS-B.IN、TBS-B.OUT、TMA、TMB、EFEM。各类枚举及端点顺序见 [schema.py](../rl_adapter/schema.py)。

| 资源 | 维数 | 列顺序 |
| --- | ---: | --- |
| PM | 8 | 空闲、加工、完工待取、清洁、中断待回盒、清洁暂停六位独热，健康位、剩余工时。健康为 1。中断加工的余时随晶圆保存 |
| LL | 8 | 目标大气、目标真空、切压余时、片数 0～2、端口已预约、在途 LAST、在途或已约定 REFILL、进片腔标志 |
| TBS 槽 | 2 | 缓冲余时、占用标志。每个槽独立计时 |
| TMA、TMB | 26、24 | 取片、旋转、放片、空闲四位独热，实际持片、动作余时、当前朝向、目标朝向。TMA 端点为两腔、PM1～4、四槽，TMB 为 PM5～9、四槽 |
| EFEM | 11 | 进片、退片、空闲三位独热，实际持片、整次交接余时、最近到达端点和目标端点。端点顺序 FOUP、LL-A、LL-B。初始未知、无目标及隔离区以全零表示 |

## 3　动作与掩码

`info["candidates"]` 和 `adapter.get_candidates()` 按执行器分组。每个候选包含下列信息。

- `actuator`、`candidate_id` 和原始二元组 `command` 唯一对应本次选择。候选编号按每个头从 0 开始。外部手动故障、恢复、重置或时间推进后必须重新读取，旧编号可能对应别的动作。
- `action_type` 和 `transfer_mode` 将原有 13 种指令组织为 7 类动作和 3 种模式。只选择实际返回的候选行，每头最多一行。
- `source`、`destination`、`resource_row` 表示起点、终点和相关端口。取片关联源，放片与旋转关联目标。空手旋转可提前到位，不绑定晶圆。
- `wafer_row`、`recipe_row`、`reentry_row` 关联 W、P/F 和重投表。无关联时为 None。初投引用配方，重投引用盒内重投行，退片绑定锁腔队首。
- `reserved_port` 是本次发令需要独占的端口，`duration_s` 是机械动作工时。WAIT 的值为 0，实际耗时取 `info["dt"]`。

| 动作类型 | 可用模式 | 作用 |
| --- | --- | --- |
| LOAD、RELOAD | NORMAL、LAST、REFILL | 正常装载，首片放妥即抽真空，或第二片装入后约定取一片回气补位 |
| EXIT | NORMAL、LAST | 逐片退回或提前结束本侧退片。损坏片送隔离，强退片回盒后等待重投 |
| PICK、ROTATE | NORMAL | 取片或转向，转向完成后另发取放指令 |
| PLACE | NORMAL、LAST | 正常放片，或退片腔收到首片后提前回气 |
| WAIT | NORMAL | 该执行器等待，也可在提交时省略 |

`get_action_mask()` 与 `info["action_mask"]` 逐行对应各头独立可选性。忙碌头返回空列表，跳过该头。按 EFEM、TMA、TMB 顺序调用 `get_conditional_mask(actor, prefix)`，前缀要包含此前所有非忙碌头，含主动 WAIT。已选动作只用于校验，直至 `step` 才实际发令。相同转向目标不必然冲突，按独占端口判定。

每个空闲头都可用 WAIT 补齐。没有后续事件且仍可行动时，条件掩码会排除只能组成全等待的选择。若策略明确等待到将来，给掩码、预检和发令传入同一个 `next_decision_at`。掩码检查本次物理合法性和组合能否补齐，不预测未来死锁。当前已受阻时先处理 `progress`，避免反复空转。

## 4　时间与统计

`step(selected, next_decision_at=...)` 返回 `(obs, reward, done, truncated, info)`。原始环境的奖励为 0.0。可省略下一时刻，按有效事件推进。若传入绝对秒数，必须有限且严格晚于当前时刻，可用小数。普通事件照常结算，故障、恢复、判损及完工可提前返回。只提供已发生的故障信息。

默认 `auto_wait=True` 只在事件模式下合并无选择的等待。可提前转向就会交回控制。指定时刻与异常边界都不会跳过。`auto_wait=False` 保留逐事件返回。`info["auto_wait_steps"]` 统计本次额外的空提交次数。

`info["dt"]` 为整个区间的实际秒数。`info["interval"]` 汇总本次发令和后续自动等待，算法可据此计算一次区间奖励。

| 字段 | 本区间的增量 |
| --- | --- |
| `completed`、`damaged_count`、`disposed_count` | 良品回盒、判损、实际隔离片数 |
| `processing_interruptions`、`fault_returns` | 加工中断次数、故障片实际回盒次数 |
| `completed_stages` | 新完工工序列表，含 `wafer_id`、`pm_id`、`stage` 和 `time_s` |
| `residence_violation_count`、`residence_overtime_s` | 新违规次数及本区间新产生的超时秒数 |
| `ready_wait_s` | 全部在制片就绪等待时间之和，单位晶圆秒。带余片切压时在切压开始处截断 |

批次离片并完成必要清洁后 `done=True`。全批成功另查 `env.get_metrics()["all_successful"]`。若 `info["progress"]["status"] == "blocked"`，可通过 `adapter.step({})` 取得原环境的 `truncated=True`、`reason="blocked"` 及等待关系。训练侧应区分物理受阻与单纯按采样长度切分轨迹。

## 5　回归核对

从仓库根目录运行 `uv run --locked python -m unittest discover -s tests -v`。测试以相同配方、同一动作和决策时刻对照原生与适配入口。以下为仓库固定轨迹，供核对接口和时钟。训练策略可以产生其他时序。

| 场景 | 片数 | 完工秒数 |
| --- | ---: | ---: |
| 单 Run | 25 | 9716 |
| 混 Run 1 | 25 | 9236 |
| 混 Run 2 | 25 | 8976 |
| 混 Run 3 | 25 | 6726 |
| 首道 125 秒中断，回盒后换腔重做 | 1 | 852 |

双片路线使用 [paired_steps](../tests/paired_path.py) 的 12 组双片和末尾单片。对照测试见 [test_rl_parity.py](../tests/test_rl_parity.py)，动作和决策边界测试见 [test_rl_adapter.py](../tests/test_rl_adapter.py)。
