# 任务一 DES 仿真系统交接手册

在 AMEC 主分支上集成时，先读[独立数据包与联调步骤](task1-amec.md)。AMEC 根目录的 `exp/datasets` 与 DES 子模块分别管理。按相对目录匹配已校验的 25 或 50 片配置，不将路径、故障清单或整批成绩传入模型。

交接对象为强化学习调度负责人。适用版本为仓库 v0.1.0 的任务一标准拓扑。交付范围包括 SimPy 仿真器、原生环境、强化学习适配器、批次运行入口及回归测试。策略网络、训练数据采样、奖励权重和模型文件由算法侧维护。接口依据为仓库中记录方案 v0 的 [RL 字段表](task1-rl-adapter.md)、现有实现和对照测试。未随仓库提供的独立策略原稿尚未逐项核对。

## 1　接收验收

在含 `uv.lock` 的根目录使用 Python 3.12 和 uv。

```sh
uv sync --locked
uv run --locked python run_simulation.py
uv run --locked python -m unittest tests.test_run_simulation tests.test_rl_parity -v
uv run --locked python -m unittest discover -s tests -v
```

1. 首条运行命令返回 JSON，检查 `status="ready"`、`info.time=0`、`obs.F=[[25,25,0]]`、`obs.W=[]`。25 片已释放，尚未进入设备。命令输出初始决策帧后退出，方便接收方检查模型输入。
2. [入口测试](../tests/test_run_simulation.py) 通过策略回调完成混 Run 1 的 25 片指定时刻回放，预期良品 25 片、工期 9236 秒。[对照测试](../tests/test_rl_parity.py) 逐步比对原生与 RL 入口的时钟、状态、日志、履历和指标。固定双片轨迹在单 Run、混 Run 1、2、3 下分别为 9716、9236、8976、6726 秒。这些数值仅验证相同输入的物理时序。
3. 全量测试覆盖设备、联合预约、驻留、故障重投和 WLC。出现偏差先记录配置、批次顺序、决策时刻和原始指令，再定位第一次状态分歧。

### 核对片数和数据来源

`uv run --locked python run_simulation.py --wafer-count 50` 应返回 `obs.F=[[50,50,0]]`。调用 `make_env(wafer_count=50)` 时默认配方整批在 0 秒释放，仅默认设备的内存副本自动匹配 25 或 50 片容量。显式设备容量不足时拒绝启动。给定 `--scenario` 文件时，片数仅用于一致性校验。

接入数据时，用 `--dataset 目录 --split train --wafer-count 50 --seed 0`。完整 V2 对应 `train_2367_vary`，配方 A 和 B 分别投入 9 片与 41 片。AMEC 包可在同目录追加 `--pm-faults` 重跑配对版，CSV 包切换成对应 PM 目录并追加该参数。比较两版的初始观测，确认策略在故障发生前得不到未来信息。`sample` 只在命令行结果顶层用于离线复核。

## 2　先跑一次真实决策

以下代码可直接在根目录 Python 会话中执行。它验证从观测、条件选择、联合下发到收到第二帧的全过程。两片都已释放，本次要求首片单独切压，另一片留在 FOUP。

```python
from environment import ClusterToolEnv
from rl_adapter import RLAdapter
from run_simulation import select_actions

env = ClusterToolEnv(batch={"W01": ("single", 0), "W02": ("single", 0)},
                     check_invariants=True)
agent_env = RLAdapter(env, auto_wait=True, time_scale_s=300)
obs, info = agent_env.reset(seed=0)

def first_dispatch(obs, actor, rows, mask, prefix):
    target = ("LOAD_LAST", "single") if actor == "EFEM" else ("WAIT", None)
    return next(row["candidate_id"] for row, ok in zip(rows, mask)
                if ok and row["command"] == target)

until = 25
selected = select_actions(agent_env, obs, info, first_dispatch, next_decision_at=until)
obs, reward, done, blocked, info = agent_env.step(selected, next_decision_at=until)
assert info["time"] == info["dt"] == 25
assert obs["wafer_ids"] == ("W01",)
assert any(r["command"] == ("PICK", "LL-A") for r in info["candidates"]["TMA"])
```

此时 W01 已到真空侧，TMA 可取片。下一步从新帧重新选择。上面的回调只验证首次交接，完整策略还要处理机械手搬运、退片、等待和异常。

## 3　接入模型

**中途交接**　用 [TrainingEnv](task1-rl-adapter.md#选择训练起点) 的 `empty`、`expert`、`random` 分别从空机、指定策略运行到指定秒数、随机决策点开始。`TrainingEnv(pm_faults=True)` 只从首版 PM 故障包的训练划分取样。接手后直接用 `t.adapter` 选动作并用 `t.step` 推进，避免第二次重置。按 `t.initial_metrics` 区分已有损坏和接手后新增损坏。

[V2 单、双 PM 故障](task1-pm-v2.md)用 `TrainingEnv(dataset="outputs/task1_pm_v2", pm_faults=True)`。训练集以外的三个划分留给评估。用 `t = TrainingEnv(starts="outputs/task1_recovery")` 和 `t.reset(mode="random", start_id="train_0000_r04")` 可以接管[两片已回盒的现场](task1-recovery.md)。恢复只重放该时刻之前的指令，未来动作、故障与标签均不进入在线策略。

**任务一 v5 批次**　从 `scenarios.v5_loader` 导入 `V5Dataset`，用 `env = V5Dataset("train").make_env("train_000_joint", "resume")` 替换默认环境构造。再创建 `RLAdapter(env)`。按批次创建环境，执行 reset 会保留该批次配置。LL 列顺序是工程假设，复现实验时记录所选解释。见[加载和抽样](../scenarios/README.md)。

**推理和批次评估**　在可信的 `my_policy.py` 中提供 `choose(obs, actor, rows, mask, prefix) -> int`。用模型对当前执行器的每个候选行打分，屏蔽 `mask[i] == False` 的行后取最大值或采样，返回 Python 内置整数 `rows[i]["candidate_id"]`。只读使用入参。`prefix` 是本次已选择的执行器到编号的映射，可用于后续动作头的条件输入。

```sh
uv run --locked python run_simulation.py --policy my_policy:choose --seed 0 --max-steps 10000
```

命令行按事件推进。`--config` 默认指向 [simulation.json](../configs/simulation.json)。策略模块由接收方提供，保持标准输出只含运行报告。`finished` 返回码 0，`blocked` 和 `step_limit` 返回码 1。达到步数上限时仍保留现场指标。非法动作抛出异常。环境 seed 不会替策略初始化随机数生成器。

**自定义场景**　构造 `ClusterToolEnv(recipes=recipes, batch=batch, faults=faults, config=...)`。配方字典的值按 PM1～9 给出秒数，0 表示不兼容。批次按输入顺序映射片号到 (配方名, 最早释放秒数)。故障区间由场景侧以 (PM 名, 故障秒, 恢复秒) 提供，策略只接收已发生的变化。每个并行采样环境独立创建实例。用 `run_episode(adapter, choose, seed=0, max_steps=10000, next_time=None)` 评估一批。它会重置环境。可提供 `next_time(obs, info)` 返回绝对决策秒数或 None。接管在途现场时直接使用适配器，避免 reset。

**训练采样**　训练侧自行持有循环，保留每步奖励、动作概率和区间信息。以下函数接收策略回调和算法侧奖励函数，采用事件驱动。

```python
def rollout(adapter, choose, score, limit=10000):
    obs, info = adapter.reset()
    for _ in range(limit):
        if info["progress"]["status"] == "blocked":
            selected = {}
        else:
            selected = select_actions(adapter, obs, info, choose)
        nxt, _, done, blocked, after = adapter.step(selected)
        reward = score(after["dt"], after["interval"])
        yield obs, info["candidates"], selected, reward, nxt, done, blocked, after
        if done or blocked:
            return
        obs, info = nxt, after
```

在 `choose` 内同步记录本次实际条件掩码、前缀和所选行的对数概率，训练时按当时的候选顺序重算。原生奖励恒为 0.0。`interval` 提供良品、损坏、违规、超时秒数、就绪等待晶圆秒、工序完成及中断等区间增量。若按时间折扣，使用实际 `dt`。采样长度耗尽单独标记，避免当作物理受阻。

## 4　观测与动作契约

| 模型输入 | 读取方式与注意事项 |
| --- | --- |
| 在制晶圆 | `W` 为 N×28，依次为工序 3、位置 18、等待与驻留 3、两道工序摘要 4。`W_extra` 补充强退、损坏、队首和重投。N 可为 0，批处理需做有效行掩码 |
| 配方与库存 | `P` 为 K×18，`F` 为 K×3（待进、其中已释放、良品）。`recipe_row[i]` 关联 W 与 P/F。`reentry` 中已回盒待重投片已计入 F |
| 设备与全局 | `resources` 按名查询，PM、LL、TBS 槽、TMA、TMB、EFEM 分别为 8、8、2、26、24、11 维。`ll_slots` 给出物理槽和 FIFO。`G` 含总片数、良品比例和时间 |
| 标识与时间 | 跨帧用 `wafer_ids` 关联晶圆，行号可能变化。向量内时间默认除以 300，`time_s`、`info["time"]`、`dt` 和 `duration_s` 保持秒。完整列号见 [schema](../rl_adapter/schema.py) 和 [字段表](task1-rl-adapter.md) |

1. `adapter.observe()` 只读编码。重置和步进返回的 `info["candidates"]` 已含三个执行器的候选。手动故障或恢复后重新读观测、`get_candidates()`、`get_action_mask()` 及底层 `env.get_progress()`，丢弃旧前缀。
2. 依 EFEM → TMA → TMB 调用 `get_conditional_mask(actor, prefix)`。空列表表示忙碌，直接跳过。主动 WAIT 也要写入前缀。`info["action_mask"]` 仅为各头独立掩码。联合约束取决于 `reserved_port`，两个独立合法动作仍可能冲突。
3. 每头最多选一行。`command` 为原生命令，`action_type` 与 `transfer_mode` 描述动作和模式。LOAD 按配方，RELOAD 按片号，EXIT 退片，PICK 取片，ROTATE 对准，PLACE 放片。LAST 提前结束本侧装卸，REFILL 约定补位。只选现场提供的组合。旋转完成后仍要另发取放命令。
4. `validate_joint_action(selected)` 只预检。`step(selected)` 一次提交所有头，才会发令并推进时间。原生 [ClusterToolEnv](../environment/env.py) 的 `get_actions()`、`validate_joint_action()` 和 `step()` 使用二元组，如 `{"EFEM": ("LOAD", "single")}`。RL 层使用整数编号。每步只调用一层的 step。

## 5　决策时机与故障排查

| 现场 | 处理 |
| --- | --- |
| 有后续事件 | 可等待。默认 `auto_wait=True` 合并只有等待的普通事件，逐事件排查设为 False。没有后续事件且仍可动作时不能无限全等 |
| 需要定时唤醒 | 给条件掩码、预检和 step 同一个 `next_decision_at`，须有限且大于当前时刻。普通事件在区间内照常结算，故障、恢复、判损和完工可提前返回。按实际时间重新决策 |
| 驻留紧迫 | 从加工完成计到取片完成。默认上限 30 秒，对准后取片需 5 秒，最迟完工后 25 秒开始取片。掩码不保证未来安全或无死锁 |
| PM 中断 | 查看 `W_extra`。按候选搬回 FOUP 后从 `reentry` 选 RELOAD。损坏片经退片送隔离。清洁暂停后仍需完成剩余 WLC |
| 受阻或完工 | `progress.status` 为 blocked 时提交空字典取得受阻返回，检查 `info["progress"]`。done 包含必要清洁，另查 `get_metrics()["all_successful"]` 判定全批良品 |
| 排查轨迹 | `env.get_log_size()` 保存游标，`env.get_logs(cursor)` 读增量，按 action_id 关联发令与完成。reset 后重置游标。`get_wafer_history()` 查片级履历，`get_rules()` 查实际工时，`get_metrics()` 查工期、WPH、损坏和驻留 |

**边界与责任**　仿真器独占时钟和设备写权限。不得读取未来故障表、直接修改状态或缩短 WLC。标准适配器限定 18 个资源。双槽共压 FIFO、EFEM 单臂、默认允许提前空转且不预约目标为工程约定。LL/TBS 故障处置及同腔进退混用尚未启用。题面依据和假设见 [QA 核对表](task1-qa-gap.md)，控制细节见 [原生手册](task1-scheduler.md) 和 [故障处理](task1-control.md)。
