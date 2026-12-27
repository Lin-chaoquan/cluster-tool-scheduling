# 任务一中间决策起点

从已有生产现场开始一次训练，策略可以直接练习并行取放、驻留冲突和尾片调度。每次恢复都会新建独立环境，重放已经发生的动作，并停在采样时刻发令之前。

本地包为 `outputs/task1_starts/`。来源是[增量训练集](task1-extra-dataset.md)中 253 个具有合格无故障示范的批次。每批取 10 个起点，共 2,530 个。同一来源的 10 个起点相关，不能拆开后再划分训练和测试。此包只用于训练，未包含验证集、压力组或故障样本。示范经过成功筛选，受阻与损坏状态需要另行评估。

本次共核验 181,773 个联合决策。抽取的起点覆盖第 99 至 13,109 秒，已有 16 至 1,364 个历史决策，现场有 1 至 7 片在制。2,420 个起点来自 `outputs.v53_study.teacher:choose`，另 110 个来自 `visualization.policy:choose`。本地交接包的 `manifest.csv` SHA-256 为 `915e30f4b6d945894030115fcf9d7f77933b44eee9763eb59cb051fcbdefbb3f`。

## 接管现场

从仓库根目录运行。恢复只需要上述起点包、当前仓库代码及标准配置，无需原示范、专家策略模块或额外模型权重。

```python
from scenarios.generate_starts import restore_start
from run_simulation import select_actions
from visualization.policy import choose

a, obs, info = restore_start("outputs/task1_starts", "train_3642_05")
assert info["time"] == 1179 and len(obs["W"]) == 7
assert a.env.get_metrics()["completed"] == 4
joint = select_actions(a, obs, info, choose)
obs, _, done, blocked, info = a.step(joint)
print(info["dt"], info["interval"])
```

这批 16 片的示例已走过 162 个联合决策。此时 TMB 可以取出 PM7 的晶圆。进片机械手也有多个可选动作，轮到当前策略决定如何调度。不要再次调用 `reset()` 或 `run_episode()`，这两个入口都会从 0 秒重开整批。

`restore_start(root, start_id)` 返回 `(adapter, obs, info)`，使用默认的 `auto_wait=True`。起始 `info` 仅含 `time`、`seed`、`rules`、`progress`、`candidates`、`action_mask`。首个训练区间从接管后第一次 `step` 算起。按 [RL 接口](task1-rl-adapter.md)依次取得条件掩码，保存实际选择及概率。单头掩码无法排除联合端口冲突。

工期和良品数沿用批次累计值。比较接管后的剩余用时，应从最终工期减去初始 `info["time"]`，同时核对全批合格、损坏、驻留和受阻。训练步数上限与受阻分开统计。不得将起点清单、来源、示范策略名、公共历史文件或其他起点的内容输入策略。

## 采样与校验

[生成器](../scenarios/generate_starts.py)只读 `train_XXXX_control` 和 `train_XXXX_vary`。检查场景及配置的原始字节摘要，使用 `evaluation.scenario.make_env` 创建新环境。设备清洁 50 秒、驻留上限 30 秒，模拟器独立维护事件和设备状态。

1. 从零重放并核对全部示范，逐步比较时刻、候选指令、条件掩码、前序头选择、选中编号、确定性概率、实际推进时长和结束边界。最后核对整批指标，要求全部良品且无驻留违规。
2. 按联合决策序号等分为十段。函数 `eligible_start(obs, info)` 要求有在制片，且至少一个动作头有两项以上合法候选，其中至少一项能立即进行进片、重投、退片、取片或放片。筛选使用当前帧独立掩码。每段取最靠近段中点的合格现场，等距选较早者。遇到无合格现场的段会停止并报错。十段为工程抽样约定，各段实际持续秒数可以不同。
3. 每批共用一份压缩记录，最长历史止于第十个起点发令前。恢复时只执行目标之前的前缀，每步重查条件掩码、联合动作和时间。对照快照验证实时观测、候选、独立掩码、进展及累计指标。环境中的在途动作、清洁和计时通过回放恢复。接管越晚，所需重放步数通常越多。

## 本地数据格式

`manifest.csv` 使用带 BOM 的 UTF-8，每行一个起点，用 `csv.DictReader` 和 `encoding="utf-8-sig"` 读取。

| 字段 | 用途 |
| --- | --- |
| `start_id`、`source_id`、`case_id` | 起点编号、训练来源、原场景名。编号末两位为 01–10 |
| `policy`、`seed` | 示范来源和环境种子。恢复时不加载示范算法 |
| `time_s`、`step` | 起点的绝对秒数、已发出的联合决策数 |
| `total_wafers`、`completed`、`wip` | 总片数、已回盒良品、设备在制片 |
| `scenario_sha256`、`config_sha256` | 原始场景与设备配置的字节摘要 |
| `snapshot_sha256`、`record_sha256` | 单个现场的紧凑 JSON 摘要和来源压缩文件摘要 |

`records/train_XXXX.json.gz` 中的 `scenario_json`、`config_json` 为原始输入文本。`prefix` 依次保存决策时刻 `time`、各头候选编号 `joint` 和实际步长 `dt`。`snapshots[start_id]` 保存 `step`、`obs`、`info`、`metrics`。多起点共用文件仅供恢复程序读取，传给策略的是当前实时观测和候选。交接时将整个目录一并复制。

## 重新生成

需保留 `outputs/v53_study/demos_256/demos.jsonl.gz`、`outputs/v53_study/extra/train/` 下对应的训练文件，以及 `data/dataset/v53_local/config/` 下容量为 25 和 50 的两份 `device_*_10_10_50_2_restart.json`。使用 Python 3.12 和仓库锁定依赖。独立测试使用临时小批次，无需本地包。

```sh
uv run --locked python -m unittest tests.test_generate_starts -v
uv run --locked python -m scenarios.generate_starts --out outputs/task1_starts --workers 3
```

已有目录会被拒绝覆盖。重新生成时指定新的 `--out`，示范文件可通过 `--demos` 指定。只有所有来源重放完成后才写入清单。不要使用生成中断的目录。
