# 任务一故障恢复示范与训练起点

本地 `outputs/task1_recovery/` 提供两种训练输入。做行为克隆时按来源逐步读出观测、候选与专家标签。做强化学习时可接管刚发生中断、故障片已回盒、即将重投、重新开工或设备已恢复的现场。两种入口都使用同一个仿真器。

本版从 128 个训练来源中保留 **113 批合格恢复示范，84,620 次联合决策，702 个中间起点**。15 个来源仅保留评测明细。入选示范的 3,379 片全部合格，共 147 次实际中断，其中首道 66 次、末道 81 次，每次都完成回盒、重投和同工序重开。54 批预设一次故障且实际中断一次。59 批预设两次，其中 34 批实际中断两次，25 批只中断一次。

## 接管一个真实现场

从仓库根目录运行。恢复只依赖交接包、当前项目和标准配置，不需要原始数据目录或专家模块。

```python
from rl_adapter.training import TrainingEnv
from scenarios.generate_recovery import restore_recovery
from run_simulation import select_actions
from visualization.policy import choose

root = "outputs/task1_recovery"
training = TrainingEnv(starts=root, seed=0)
initial, first = training.reset(mode="random", start_id="train_0000_r01")
assert first["time"] == 588
a, obs, info = restore_recovery(root, "train_0000_r04")
assert info["time"] == 789
assert set(obs["reentry_ids"]) == {"W04", "W05"}
joint = select_actions(a, obs, info, choose)
obs, _, done, blocked, info = a.step(joint)
print(info["dt"], info["interval"])
```

本例有 16 片。以下是入选示范的已发生事件，时刻均为绝对秒。两片分别在不同腔室做第二道加工时中断。

| 晶圆 | 加工中断 | 回到 FOUP | 重投发令 | 重新开工 |
| --- | --- | ---: | ---: | --- |
| W04 | PM8，588 秒 | 719 | 789 | PM5，959 秒 |
| W05 | PM7，709 秒 | 789 | 924 | PM6，1,059 秒 |

接管 `train_0000_r04` 时，先前 126 次联合决策已经执行，W05 刚回盒，两片都在待重投表。W04 尚未发出重投指令。新策略可以独立选择合法动作。不要再调用 `reset` 或 `run_episode`，这会从空机重新开始。环境时钟、在制片、计时和累计指标全部延续，训练奖励从接管后的首个 `step` 开始计算。若衡量剩余时间，用最终工期减去起始绝对时刻，并同时检查全批合格与驻留违规。

同一编号下，`TrainingEnv.reset` 与直接调用 `restore_recovery` 得到相同的观测和决策信息，各自维护独立环境。省略 `start_id` 时，`training.reset(mode="random")` 按清单抽样。同来源起点高度相关。按来源均匀抽样可避免含更多中断的批次权重过大。

## 逐步读取示范

```python
from scenarios.generate_recovery import iter_demonstration

for obs, candidates, heads in iter_demonstration("outputs/task1_recovery", "train_0000"):
    for actor, head in heads.items():
        i = head["candidate_id"]
        assert head["mask"][i]
        command = candidates[actor][i]["command"]
        # 将 obs、当前头、候选、prefix、mask 与标签 i 配对。
```

每个入选的 `source_id` 对应一条完整示范。同一批有多个起点时只需按来源读一次。迭代器通过在线接口重建当前状态，核查动作、实际步长和结束边界。完整消费后会复核最终指标。每头包含原始候选命令 `commands`、前序选择 `prefix`、实际条件掩码 `mask`、选中的零基编号 `candidate_id` 与确定性概率 `probability=1`。概率描述示范规则，不可当作待训练模型的旧策略概率。

## 样本如何入选

本次固定 V2 训练来源 `train_0000` 至 `train_0127`，未使用验证、测试或压力划分。先校对配对无故障输入的摘要、配方和库存，再分别用工作台并行规则与本地专家从第 0 秒运行，环境种子为 0，每次最多 2,800 次联合决策。两者都没有合格示范时加跑 SPT。所有尝试均写入明细。

1. 以 `evaluation.scenario.make_env` 创建独立环境。设备保持清洁 50 秒、驻留上限 30 秒、加工故障回盒后同工序重做。策略只收公开观测、当前候选、条件掩码和前序头选择。不同策略面对相同的绝对故障时刻，实际是否中断按日志判定。
2. 要求整批完成、全部良品、零损坏、零驻留违规。必须实际中断加工至少一次，且每次中断都按片号核实强退、物理回盒、RELOAD 发令以及同工序重新开工。预设两次故障时，某个策略可能只实际中断一次。未中断的运行保留在明细中，不生成恢复示范。
3. 合格轨迹中取工期最短者，并列时优先工作台规则。逐步重放并复核候选、动作、时间、每片恢复履历和整批指标。选择使用了整批结果，适用于离线示范。评估在线策略时应分别报告每条策略的完整尝试，包括未命中和失败。
4. 在实际事件后的首个决策点保存现场。重投取发令前的帧。同一时刻有多种事件时合并现场，`phase` 用加号连接。事件值分别为 `interrupt` 中断、`returned` 回盒、`reload` 重投发令前、`restart` 重开工和 `recovery` 设备恢复。恢复时仅重放该时刻之前的动作，实时观测和指标必须匹配快照。起始 `info` 只含 reset 的公开字段。

| 规则 | 尝试批次 | 整批合格 | 合格且完成实际中断恢复 | 入选 |
| --- | ---: | ---: | ---: | ---: |
| 工作台并行规则 | 128 | 94 | 94 | 40 |
| 本地专家 | 128 | 108 | 66 | 66 |
| SPT 兜底 | 22 | 21 | 7 | 7 |

SPT 只运行在前两者都无合格恢复示范的来源。故障时刻依据工作台并行规则离线定位，更换策略后可能打断其他片或不打断加工。入选批数不能代替策略的成功率。

## 包结构与复现

| 文件 | 内容 |
| --- | --- |
| `summary.json` | 版本、抽取与入选来源数、联合决策总数、实际中断与起点数 |
| `details.csv` | 每次尝试的策略、工期、成功、实际中断、回盒、重开工、是否入选、失败信息及输入摘要 |
| `manifest.csv` | 每个起点一行，含 `start_id`、`source_id`、`case_id`、`phase`、时刻、历史步数、库存、来源、输入和快照摘要 |
| `records/train_XXXX.json.gz` | 按来源保存场景和配置原文、完整逐步动作 `steps`、恢复履历 `chains`、累计指标及可接管快照 `snapshots` |

文件是离线存储，包含重建环境所需的预设故障和整批动作。禁止将文件、清单、策略标识、阶段标签、故障表、未来动作或最终成绩作为在线策略特征。只给策略传入统一回调参数。重建起点不会动态加载记录中的策略名。

要重新生成，先准备 V2 无故障包、V2 故障包、对应的两份设备配置及可信的本地专家模块。使用 Python 3.12 及仓库锁定依赖。已有目录拒绝覆盖，复现时改变 `--out`。只运行测试无需本地大包。

```sh
uv run --locked python -m unittest tests.test_generate_recovery -v
uv run --locked python -m scenarios.generate_recovery --expert outputs.v53_study.teacher:choose --count 128 --workers 5 --out outputs/task1_recovery
```

本次额外专家文件 `outputs/v53_study/teacher.py` 的 SHA-256 为 `4fdcd1d22b827d483bc2dea6322a12dd3cd91ce1c22c1e67780549906593fb46`。省略 `--expert` 仅运行仓库内工作台规则和必要的 SPT 兜底，入选结果可能不同。代码见[生成和接管](../scenarios/generate_recovery.py)，动作格式见 [RL 接口](task1-rl-adapter.md)，无故障起点见[中间决策起点](task1-starts.md)。
