# 任务一仿真系统 · 调度算法交接手册

[DES 交接](des-handover.md) · [控制细节与故障处理](task1-control.md) · [策略运行入口](../run_simulation.py)

本手册说明原生接口。强化学习同学另见 [RLAdapter 接入与特征对照](task1-rl-adapter.md)，其中列出 28 维晶圆状态、双槽与重投关联、候选编号和条件掩码。

## 01　接入仿真环境

调度算法统一调用 `environment.ClusterToolEnv`。每次读取观测和候选，选择 EFEM、TMA、TMB 的动作及下一次决策时刻。SimPy 负责推进时间并更新设备。所有时间以秒计，支持小数。

### 默认晶圆路线

| 执行器 | 取片位置 | 可放位置 |
| --- | --- | --- |
| EFEM | FOUP 晶圆盒 | LL-A 进片锁腔 |
| TMA | LL-A，随后从首道 PM 取片 | 先送 PM1～4 中的兼容腔，再送 TBS 的 IN 槽 |
| TMB | TBS 的 IN 槽，随后从末道 PM 取片 | 先送 PM5～9 中的兼容腔，再送 TBS 的 OUT 槽 |
| TMA、EFEM | TMA 从 OUT 槽取片 | TMA 送至 LL-B，EFEM 再从 LL-B 退回 FOUP |

系统在交接完成后自动启动切压、缓冲、加工或清洁。搬运和提前转向均由调度方发令。实际进退口查 `info["rules"]["LL"]` 中的 `load_port_id` 和 `unload_port_id`。

### 跑通前两次决策

在仓库根目录用 `uv run --locked python` 运行。以下示例使用默认接线和初始朝向。

```python
from environment import ClusterToolEnv

env = ClusterToolEnv(batch={"W01": ("single", 0)}, check_invariants=True)
obs, info = env.reset(seed=0)
assert ("LOAD", "single") in info["candidates"]["EFEM"]

obs, reward, done, truncated, info = env.step(
    {"EFEM": ("LOAD", "single")}, next_decision_at=25
)
assert info["time"] == 25 and ("PICK", "LL-A") in info["candidates"]["TMA"]
obs, reward, done, truncated, info = env.step({"TMA": ("PICK", "LL-A")})
assert info["time"] == 30 and info["dt"] == 5
assert obs["devices"]["TMA"]["held_wafer_id"] == "W01"
print(info["candidates"]["TMA"])
```

第 25 秒 LL-A 已到真空，第 30 秒 TMA 持有 W01。若要送往 PM2，先发 `("ROTATE", "PM2")`，到位后重新查询候选，再发 `("PLACE", "PM2")`。

**如何继续**　读取 `info["progress"]["status"]`。`pending_event` 表示可等下一事件，也可以立即发令。`action_available` 表示可直接交接，`rotation_required` 表示需先转向。遇到 `blocked` 或 `finished` 时按第 05 节处理。

> 速查顺序　02 设备状态　·　03 晶圆与特征　·　04 动作表　·　05 时间与异常　·　06 验收

## 02　读取设备状态

通过 `obs["devices"][设备或槽号]` 读取快照。`env.observe()` 可重读当前现场。每台设备都有字符串 `state`、状态开始时刻 `state_started_at_s`、已持续时间 `state_elapsed_s`、预计阶段结束时刻 `scheduled_end_at_s` 和剩余时间 `remaining_time_s`。无计时任务时结束时刻为 `None`。EFEM 的剩余时间涵盖整次交接，到期时刻仅对应当前阶段。

### 状态名称与数值编码

下表数字用于 `obs["resources"]`。默认有 18 个资源项，FOUP 只提供设备快照。LL 和 TBS 槽的向量不含状态码。FOUP、LL、TBS 槽也预留 `FAULT`，当前仅启用 PM 故障。

| 设备 | 状态及含义 |
| --- | --- |
| FOUP 晶圆盒 | `IDLE` 空闲，`PICKING` 出盒，`RETURNING` 良品回盒，`RETURNING_FOR_REENTRY` 故障回盒，`DISPOSING` 隔离 |
| EFEM 大气侧搬运 | 0 `IDLE`，1 `TRANSPORTING` 运输，2 `PLACING` 放片，3 `UNLOADING` 退片，4 `FAULT` 预留 |
| TMA、TMB 真空机械手 | 0 `IDLE`，1 `PICKING` 取片，2 `ROTATING` 旋转，3 `PLACING` 放片，4 `FAULT` 预留 |
| LL-A、LL-B 锁腔 | `ATMOSPHERIC` 大气，`PUMPING_DOWN` 抽真空，`VACUUM` 真空，`VENTING` 回气 |
| TBS 缓冲槽 | `EMPTY` 空槽，`BUFFERING` 缓冲中，`READY_FOR_PICKUP` 可取。默认每站的 IN、OUT 独立计时 |
| PM1～9 工艺腔 | 0 `IDLE`，1 `PROCESSING` 加工，2 `AWAITING_PICKUP` 完工待取，3 `CLEANING` 清洁，5 `CLEANING_PAUSED` 清洁暂停，7 `AWAITING_RETURN` 中断待回盒 |
| PM 兼容保留码 | 4 `PROCESSING_PAUSED`、6 `AWAITING_DISPOSAL`。当前加工中断走状态 7 |

### 调度时还要检查什么

| 现场问题 | 关键字段 |
| --- | --- |
| PM 是否健康 | `is_faulted` 与工艺状态独立。故障腔禁止接新片，待取片仍可按候选取走 |
| 机械手是否真的持片 | TM 看 `held_wafer_id`。取片中的 `target_wafer_id` 仍在源设备。朝向看 `facing_port_id`，动作目标看 `target_port_id`。EFEM 持片看 `current_wafer_id` |
| LL 能否交接 | 查稳定气压、`wafer_count`、`slots`。队首为 `current_wafer_id`，出片顺序为 `occupied_slot_ids`。切压期间两侧都禁止交接 |
| 空槽能否使用 | `obs["reserved"]` 列出独占端口，`reserved_slots` 记录实际交接槽号。`lock_actions` 是在途指令，`refill_after_pick` 表示取一片后回气补位 |

> 最终以当前候选为准。TM 空闲时也可能持片，LL 目标真空时可能还在抽气，PM 空闲时也可能停机。

## 03　跟踪晶圆与构造特征

`obs["wafers"]` 只含已出盒、尚未回盒或隔离的在制片。初始时可以为空。出盒、回盒或隔离都会改变行数，跨决策用 `wafer_id` 跟踪。全批次记录由 `env.get_wafer_history()` 按片号返回。

### 晶圆字段

| 字段 | 含义 |
| --- | --- |
| `wafer_id`、`recipe_id`、`location_id` | 片号、配方名、当前实际位置。LL 位置记腔号，具体槽号查设备快照 |
| `completed_stages`、`release_at_s` | 已完成工序数 0、1、2，以及允许初投的最早时刻 |
| `ready_for_pickup_at_s`、`residence_deadline_s` | 就绪起点与最晚合规离腔时刻。开始取片清除前者，实际取出才清除后者 |
| `quality`、`damage_reason`、`is_returned` | `normal` 正常、`damaged` 损坏、`scrapped` 报废（保留）。另记损坏原因和良品回盒标志 |
| `return_required`、`interrupted_stage`、`interrupted_pm_id`、`remaining_processing_s` | 强制回盒标志、中断工序、原 PM、剩余有效工时。临时回盒后仍可在 `obs["reentry"][片号]` 查中断详情，直到再次开工 |

### 数值观测与行对应关系

| 观测 | 默认形状与顺序 |
| --- | --- |
| `W[i]` | 对应 `wafers[i]`，默认每片 29 列。`0:3` 为完成阶段数独热编码，`3:22` 为位置独热编码 |
| `W[i][22:29]` | 依次为就绪等待秒数、驻留余量、驻留是否生效、首道最短工时及兼容腔数、末道最短工时及兼容腔数。余量为负表示超时 |
| `P[recipe_row[i]]` | 该片配方的 9 个工时，依次对应 PM1～PM9。0 表示该腔不兼容 |
| `F[配方名]` | [待进片数，已释放待进片数，良品回盒数]。前两项包含已回盒的待重投片 |
| `G` | [总片数，良品回盒比例，当前仿真秒数] |
| `resources[设备号]` | EFEM、TM 为 [状态码，持片标志，剩余秒数]。PM 为 [状态码，健康标志，剩余秒数]，健康为 1 |
| `resources[腔号或槽号]` | LL 为 [目标大气，目标真空，切压余秒，有片标志]。TBS 槽为 [缓冲余秒，有片标志] |

默认 19 个位置依次为 FOUP、EFEM、TMA、TMB、LL-A、LL-B、TBS-A.IN、TBS-A.OUT、TBS-B.IN、TBS-B.OUT、PM1～9。改变缓冲站数量时，位置列宽与之后的下标会变化。

> 策略若需要精确朝向、双槽占用和重投进度，应同时读取设备、预约和晶圆快照。仅用 W 和资源向量会丢失这些信息。

## 04　提交动作与联合决策

`info["candidates"]` 和 `env.get_actions()` 按执行器返回 `(动作名, 目标)` 列表。按名称和目标匹配，列表下标会随现场变化。忙碌设备的列表为空，发令时省略。

### 全部 13 个动作

| 执行器 | 动作名 | 目标 | 适用条件及结果 |
| --- | --- | --- | --- |
| EFEM | `LOAD` | 配方名 | 从已释放的同配方初投片中按输入顺序选首片。默认装满两片或无待进片后抽真空 |
| EFEM | `LOAD_LAST` | 配方名 | 空腔进首片，仍有后续片时，本片放妥即抽真空 |
| EFEM | `LOAD_REFILL` | 配方名 | 装入第二片，约定 TMA 取走一片后带余片回大气补位 |
| EFEM | `RELOAD` | 晶圆编号 | 指定已回盒的中断片。该工序须有健康的兼容腔 |
| EFEM | `RELOAD_LAST` | 晶圆编号 | 以重投片作为首片，放妥后提前抽真空 |
| EFEM | `RELOAD_REFILL` | 晶圆编号 | 以重投片作为第二片，取走一片后回气补位 |
| EFEM | `EXIT` | `None` | 退片腔回到大气后取队首，取空并完成退片后抽真空 |
| EFEM | `EXIT_LAST` | `None` | 退片腔满且腔外还有在制片，送完本片后带余片抽真空 |
| TMA / TMB | `PICK` | 源端口 | 空手且已对准可取片的源端口。取片完成才实际持片 |
| TMA / TMB | `ROTATE` | 目标端口 | 空手可提前转向尚未就绪的来源，持片可提前转向尚未空闲的兼容目标。到位后另发取放指令 |
| TMA / TMB | `PLACE` | 目的端口 | 持片、已对准且目标可接片。退片腔装满或无其他在制片时回气 |
| TMA | `PLACE_LAST` | 退片腔号 | 退片腔为空且另有在制片，本片放妥后提前回气 |
| 空闲执行器 | `WAIT` | `None` | 该执行器不启动新动作。等待时长由下一决策时刻控制 |

EFEM 进退片均须相应锁腔已到大气，TM 与锁腔交接须到真空。进片前 FOUP 的 `waiting_count > 1` 时，空腔可选进片的 `_LAST`，已有一片可选 `_REFILL`。待进数含未释放及暂不能重投的晶圆。选择普通进片后不能补发切压指令。LL 用腔号 `LL-A`，TBS 用槽号 `TBS-A.IN`，PM 用设备号 `PM2`。

### 同一时刻可以并发发令

```python
from environment import ClusterToolEnv

env = ClusterToolEnv(batch={"W01": ("single", 0), "W02": ("single", 0)})
obs, info = env.reset()
joint = {"EFEM": ("LOAD_LAST", "single"), "TMB": ("ROTATE", "TBS-B.IN")}
assert all(cmd in info["candidates"][actor] for actor, cmd in joint.items())
obs, _, _, _, info = env.step(joint, next_decision_at=15)
assert obs["devices"]["LL-A"]["state"] == "PUMPING_DOWN"
```

> 每台执行器最多提交一条指令。即使单项都合法，组合仍可能争用端口。非法组合整组抛出 `ValueError`，现场和时钟保持不变。

## 05　决策时刻、驻留与故障

`env.step(actions, next_decision_at=t)` 返回 `(obs, reward, done, truncated, info)`。同刻事件全部结算后再返回。读取 `info["time"]` 获取当前绝对时刻，`info["dt"]` 是实际经过秒数，`info["reason"]` 是返回原因，两者仅在 step 后提供。奖励固定为 0.0，算法自行定义目标。

### 选择下一次决策时间

| 返回原因 reason | 返回条件及调度方操作 |
| --- | --- |
| `event` | 未指定时刻时，推进至下一个有效事件，含设备中间阶段 |
| `decision` | 到达指定的绝对秒数。必须严格晚于当前时刻，可取小数。普通设备完成时更新状态，继续等待 |
| `fault`、`recovery`、`damage` | 故障、恢复或驻留判损可提前打断等待。重新读状态和候选，下一步重新指定时刻。策略不可读取未来故障表 |
| `finished` | 良品回盒、损坏片隔离且本批必要清洁完成，`done=True`。全部成功另查 `env.get_metrics()["all_successful"]` |
| `blocked` | 无期限等待且无可行进展时，`truncated=True`、`dt=0`。查 `get_progress()` 的等待关系与未完成晶圆 |

当 `info["progress"]["status"]` 为 `pending_event` 时，可用 `env.step({})` 等待。若现场没有后续事件但仍可直接行动或转向，纯等待会抛出 `ValueError`。需要主动等待一段时间时可指定绝对时刻。

### 合法动作仍可能造成驻留超时

默认 PM 完工后须在 30 秒内实际取出。取片耗时 5 秒，空转耗时 10 秒。假设 PM 在第 245 秒完工，且机械手无其他占用，以下是合规的最晚时刻。

| 最晚开始旋转 | 已对准后启动 PICK | 取片完成并开始 WLC | 清洁结束后可接新片 |
| --- | --- | --- | --- |
| 260 秒 | 270 秒 | 275 秒 | 325 秒 |

### 异常片怎么走

加工中断时，`return_required=True`。第一道中断由 TMA 送退片腔，第二道中断由 TMB 经 OUT 槽交给 TMA 再送退片腔。EFEM 实际送回 FOUP 后清除标志，暂不计完工。查 `obs["devices"]["FOUP"]["reentry_wafer_ids"]`，按片号重投。末道重投经 IN 槽，保留首道进度。

默认 `restart` 重做中断工序，`resume` 只补剩余工时。有其他健康兼容腔时只能选其他腔，全停则等恢复。仅原腔恢复时允许清洁后返回原腔，属于工程约定。已完工待取时故障仍可取片，驻留继续。停机期间取片，恢复后做完整清洁。清洁中断则补足剩余时间。

> 同刻先结算设备完成，再处理故障。放片到期若目标 PM 仍故障，TM 继续持片。驻留超时按项目约定判损，沿退片通道送隔离区，不能重投。

## 06　配置、指标与联调验收

在仓库根目录使用 Python 3.12 和锁定的依赖。下方时序来自任务一固定验收轨迹，供联调时逐项核对。LL 进退混用和 LL、TBS 故障尚未启用。

### 场景输入与模型边界

| 入口 | 用法 |
| --- | --- |
| `recipes`、`batch` | 配方名映射到 PM1～9 工时列表。片号映射到 (配方名, 释放时刻)。默认 25 片。单片调试请显式给一片 |
| `config`、`env.get_rules()` | 默认配置入口为 `configs/simulation.json`。设备参数和故障处置分别见 `device_models.json`、`fault_rules.json`。查询规则可获取锁腔方向、缓冲槽名、空转与 PM 规则 |
| `faults`、`env.set_fault()` | 测试端可传入 (PM 编号, 开始秒数, 恢复秒数) 列表或手动注入。当前只启用 PM 故障。每次 reset 重建设备、时钟、晶圆及日志 |

**默认工时**　EFEM 进片运输 12 秒、放片 3 秒、退片 5 秒。LL 切压 10 秒。TM 取、转、放分别为 5、10、5 秒。TBS 进退缓冲为 50、2 秒。PM 每次离片后清洁 50 秒。

**工程约定**　每腔双槽共压、按入腔顺序逐片取出，EFEM 暂按单臂服务两腔。默认允许提前转向，空转不预约目标。LL-A 和 LL-B 初始均为大气，空退片腔在第 0 秒自动开始抽真空。

### 对照一条完整的正常路径

```text
uv run --locked python -m unittest tests.test_environment -v
uv run --locked python -m tests.run_official_examples
uv run --locked python -m unittest discover -s tests -v
```

单片回归中，W01 在 0 秒出盒。经 LL-A 后，PM2 加工 45～245 秒，TBS-A.IN 缓冲 265～315 秒，PM6 加工 335～635 秒，TBS-B.OUT 缓冲 655～657 秒，经 LL-B 在 **692 秒**回盒。清洁时段为 250～300 秒和 640～690 秒。

### 结果读取与复核

| 方法 | 重点字段或用途 |
| --- | --- |
| `env.get_metrics()` | `completed` 良品数，`makespan_s` 工期（完工前为 `None`），`wph` 每小时良品数，`pm_utilization` 含加工与清洁，`residence_violation_count` 驻留违规数，`damaged_count` 损坏数 |
| `env.get_logs()` | 用 `action_id` 关联发令与结果，用 `occupied_slots` 核对共用切压。清洁完成的片号对应已离腔的原片 |
| `env.get_wafer_history()` | 首次进片 `entered_at_s`，首次开工 `processing_started_at_s`，末道完工 `processing_completed_at_s`，良品回盒 `returned_at_s`，最近故障回盒 `last_return_to_foup_at_s`，隔离 `isolated_at_s` |

> 复核报告位于 `outputs/official_examples/时间戳/index.html`。打开混 Run 1 的双片并行记录，W02 在 707 秒回盒，W01 在 712 秒回盒。W02 的末道工时更短，先完成。
