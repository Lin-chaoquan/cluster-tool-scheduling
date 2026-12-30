# AMEC 任务一独立数据集与训练接入

新增 [V2 续作接入](task2-resume.md) 和 [恢复训练实验](../tools/recovery_lab/README.md)。原版 task1_v2 默认 restart，task1_v2_resume 使用独立设备配置和示范。

适用于 [AMEC 主分支快照 c7211df](https://github.com/gausung33-bot/AMEC/tree/c7211df0c600c549a6c77db55426ad5db025bf91)。按该仓库 [README](https://github.com/gausung33-bot/AMEC/blob/c7211df/README.md) 和 [实验目录说明](https://github.com/gausung33-bot/AMEC/blob/c7211df/exp/README.md)，数据统一放在 AMEC 自己的 `exp/datasets/`，仿真代码放在 `DES/cluster-tool-scheduling/`。旧版 `phase2/des_integration/` 工作区的目录约定不同。

## 先验证安装

1. 使用带 `AMEC/training/train_PPO.py` 和 `exp/configs/` 的 AMEC 主分支。激活其 `amec` 环境。以下命令从 **AMEC 根目录** 运行。
2. DES 子模块须含 `evaluation/task1_profiles.py` 和 `scenarios/check_amec.py`。原 AMEC 固定的 `1840e70` 未提供本适配。按片数筛选还需要 `scenarios/selection.py` 和新版起点加载器。若尚未推送，可以从本地 `amec_des_wafer_count.bundle` 读取包含这些功能的提交。先核对 `git -C DES/cluster-tool-scheduling status -sb`，仅在子模块无本地修改时更新，并记录原提交以便回退。

```sh
git -C DES/cluster-tool-scheduling bundle verify ../../amec_des_wafer_count.bundle
git -C DES/cluster-tool-scheduling fetch ../../amec_des_wafer_count.bundle refs/heads/main
git -C DES/cluster-tool-scheduling switch --detach FETCH_HEAD
```

该例假设将 bundle 与 AMEC 的 README 放在同级，子模块已有基线 `1840e70`。若使用本机更新后的 DES 仓库，第二条的 bundle 路径也可换成该仓库绝对路径。按原 AMEC 主仓库记录重新执行 `git submodule update` 会回到旧版，团队发布时应同步子模块提交号。

3. 将 `amec_task1_v2.zip` 原样解压到 AMEC 根目录，保留已有 `synthetic_v1`、`long_validation_v1` 和 `long_v1`。三套新数据均含独立索引，不必复制 DES 的 `outputs`、原始 CSV 或本地专家模块。

```text
exp/datasets/
  task1_v2/                 PPO、策略评估及配对场景
    train_manifest.json     8,192 行
    validation_manifest.json、test_manifest.json、stress_manifest.json   各 1,024 行
    scenarios/task1-v2-25/  短批
    scenarios/task1-v2-50/  长批
    configs/                两份固定设备 JSON
  task1_v2_il/              普通行为克隆
    train_manifest.json     366 条示范
    trajectories/           每批一个 .jsonl.gz
    scenarios/、configs/    对应输入和设备配置
  task1_v2_starts/          中途接管
    normal/                 manifest.json 和 records/，2,530 个起点
    recovery/               manifest.json 和 records/，702 个起点
```

4. 用 AMEC 的 Python 运行以下快速检查。仅安装场景包时可省略两个可选参数。

```sh
python -B DES/cluster-tool-scheduling/scenarios/check_amec.py --il-dir exp/datasets/task1_v2_il --starts-dir exp/datasets/task1_v2_starts
```

检查使用原生 `Rollouts`、`load` 和 `Episode.collect`。在 CPU 内存中更新随机模型，检查 PPO 断点重放，抽四条训练示范做监督学习反向传播，再验证两个固定接管时刻。只读取留出集清单，不用验证、测试或压力集做训练。无需下载权重，不会覆盖已训练模型。

## 按片数选择训练数据

`wafer_count` 指生产批次的投入总数。DES 的 CSV 清单用 `total_wafers`，AMEC 的 JSON 清单用 `n`，加载场景时再核对 `len(batch)` 和配方片数。一个生产编号有普通和 PM 两个版本。下表按**对**统计完整 V2，每对在 AMEC 清单里占两行。

| 每批片数 | train | validation | test | stress |
| --- | ---: | ---: | ---: | ---: |
| 25 | 213 | 48 | 42 | 39 |
| 35 | 0 | 21 | 10 | 0 |
| 50 | 189 | 0 | 0 | 0 |

四个划分均含 15～25 片。训练长批为 30～50 的偶数，验证、测试、压力长批分别取 27～37、27～49、39～49 的奇数。保留这种片数偏移有助于观察跨批长泛化。要在四个划分对比同一片数，可选 25。50 片只能报告训练集上的结果，不能当成独立测试成绩。

### 直接抽取或中途接管

从 AMEC 根目录在 Python 中运行。`TrainingEnv` 的 `dataset` 可直接传 `DATASETS / "task1_v2"`，也可传下面的 `AMECDataset` 实例。原始 JSON 保持不变，片数约束适用于显式编号和随机抽样。

```python
from AMEC.common.paths import DATASETS, use_des
use_des()
from scenarios.amec import AMECDataset
from rl_adapter.training import TrainingEnv

ds = AMECDataset(DATASETS / "task1_v2")
normal = ds.ids("train", wafer_count=50, pm_faults=False)
assert len(normal) == 189 and len(ds.train_ids(wafer_count=50)) == 378
t = TrainingEnv(dataset=ds, wafer_count=50)
obs, info = t.reset(mode="empty", seed=0)  # 从两版合并的训练清单抽一批
obs, info = t.reset(scenario=normal[0] + "_pm")  # 指定某一批的故障版
assert t.initial_metrics["total"] == 50

saved = TrainingEnv(starts=DATASETS / "task1_v2_starts/recovery", wafer_count=50)
obs, info = saved.reset(mode="random", seed=17)
assert saved.initial_metrics["total"] == 50
```

已有起点包中，50 片对应 130 个普通起点和 47 个故障恢复起点。按原始总数筛选，即使接手时已经完成部分晶圆也不会换批。无匹配时 `ids` 返回空元组，`TrainingEnv.reset` 报错并保留上一次成功加载的现场。模型仍只读取当前观测和合法候选。

### 交给 AMEC 原生 PPO

原生 `train_PPO` 按 `--data-dir` 读取清单。只想训练某种片数时，先从完整包导出新目录。只筛选 train，保留普通与 PM 配对，完整复制 validation、test、stress。导出会校验摘要、库存和配对顺序。目标目录已存在时拒绝覆盖。若已解压相同子集，可直接执行检查和训练命令。

```sh
# 从 AMEC 根目录进入 DES 子模块
cd DES/cluster-tool-scheduling
python -m scenarios.amec --dataset ../../exp/datasets/task1_v2 --wafer-count 50 --out ../../exp/datasets/task1_v2_train50
cd ../..
python -B DES/cluster-tool-scheduling/scenarios/check_amec.py --data-dir exp/datasets/task1_v2_train50
python -B -m AMEC.training.train_PPO --data-dir exp/datasets/task1_v2_train50 --no-online-scenarios --device cpu
```

若收到预生成的 `amec_task1_v2_train50.zip`，在 AMEC 根目录解压即可使用 `exp/datasets/task1_v2_train50`。50 片子集的训练清单有 378 行，三个评测清单各有 1,024 行。普通和故障版各占一半。该子集用于专项训练，完整 V2 仍适用于混合片数训练。导出不会生成新的模仿学习标签或接管记录。原生训练所需权重见下节。

## 直接运行原生训练入口

### PPO

```sh
python -B -m AMEC.training.train_PPO --data-dir exp/datasets/task1_v2 --no-online-scenarios --device cpu
```

需 AMEC 原有配套 Actor、Critic 和基础权重。`--no-online-scenarios` 必须显式传入，默认在线生成器限制每批最多 25 片。关闭后，训练与验证均从此目录读取。实际数据源以合并配置的 `data_dir` 和 `online_scenarios` 为准。加 `--print-config` 可以先检查配置。

每个生产编号提供一份普通版和一份后缀为 `_pm` 的故障版。文件名不同，便于分别记录回放和性能。固定训练清单各占 50%，此时在线生成器的 `fault_prob=0.2` 不再控制抽样。可通过 `ds.ids("train", pm_faults=False)` 与 `ds.ids("train", pm_faults=True)` 自行配比。使用 validation 选型，冻结后再分别评测 test 和 stress。每个留出集为 128 个来源 × 4 个变体 × 2 种工况。统计时注意同源配对。

### 模仿学习

```sh
python -B -m AMEC.training.train_IL train --data-dir exp/datasets/task1_v2_il --validation-dir exp/datasets/long_validation_v1 --teacher-share 0 --device cpu
```

训练包只收录 253 条普通和 113 条故障示范，去重后为 359 个来源。共 266,393 个联合决策，包含真实候选、条件掩码、动作标签和未完成的转向标记。轨迹仅来自 train。继续用 AMEC 独立的 `long_validation_v1` 做带标签的验证。PPO 用的 V2 验证集没有专家标签，适合闭环评测。原生 `train_cases()` 校验旧 80 条合成输入，`--teacher-share` 应保持 0。

原生 `behavior_cloning.load` 会先构造全部帧，再将批内不同长度的张量补齐。整包训练会消耗较多内存。快速检查只取四条，首次安装可先做该检查。需要小包时，导出命令可加 `--limit 4`，分别取 4 个普通和 4 个恢复来源。已训练的长批模型仍应另行评估，AMEC 的原有片数特征保留除以 25 的尺度。

## 直接从 Python 调用

```python
from AMEC.common.paths import DATASETS, use_des
use_des()

from scenarios.amec import AMECDataset
from rl_adapter.training import TrainingEnv
from scenarios.amec_episode import training_episode

ds = AMECDataset(DATASETS / "task1_v2")
assert len(ds.train_ids()) == 8192
key = "train_0027_vary_pm"
env = ds.make_env(key)
assert env.get_metrics()["total"] == 50
t = TrainingEnv(dataset=ds)
obs, info = t.reset(mode="expert", scenario="train_0000_control_pm",
                    policy="visualization.policy:choose", start_time=709)
assert t.initial_metrics["processing_interruptions"] == 2

saved = TrainingEnv(starts=DATASETS / "task1_v2_starts/recovery")
obs, info = saved.reset(mode="random", start_id="train_0000_r04")
ep = training_episode(saved, obs, info, seed=42)
assert ep.info["time"] == 789
assert set(ep.o["reentry_ids"]) == {"W04", "W05"}
# 已有 AMEC 策略 net 时，用 records, metrics = ep.collect(net, 32, "sample")
```

`AMECDataset` 首次读取某个划分时构建编号索引。`path(key)` 校验原文件摘要，`config(key)` 校验配套配置，`make_env(key)` 始终返回独立环境。`TrainingEnv(dataset=ds)` 的随机、指定场景入口都限定 train。`TrainingEnv(starts=...)` 接受 JSON 及旧 CSV 起点清单，缓存只读索引，文件变化后重新读取，接管时仍校验压缩记录和快照。

`training_episode` 使用刚取得的观测与同一个适配器。它从已发生的指令恢复转向历史，保留原时钟、驻留和退片进度。后续由 `ep.collect` 独占推进。`ep.initial_metrics` 保存交接前的累计值，`delta_faults`、`delta_processing_interruptions`、`delta_fault_returns` 分别是本段新增故障、中断和回盒次数。原生 `train_PPO` 仍从空机开始，练习中途恢复需调用此接口。不要二次 reset。接口不会向在线策略提供场景编号、故障表、未来恢复、示范标签或最终成绩。

## 数据约定与复现

每个 `{split}_manifest.json` 是 UTF-8 无 BOM 的 JSON 数组，条目以 `trajectory_id` 为键，`scenario` 和 `config` 均为包内相对路径。场景保持 DES 版本 1 字段和字节顺序。只传入场景路径时，`evaluation.scenario.make_env` 根据约定的 `scenarios/task1-v2-25`、`scenarios/task1-v2-50` 目录选择配套设备文件并核验摘要。超出 25 片的批次用容量 50 的虚拟 FOUP，属于工程扩展。驻留上限 30 秒、清洁 50 秒、加工中断回盒重投的约束不变。旧场景仍用默认设备，显式指定配置优先。

如需重建，可在 **DES 仓库根目录** 准备 V2 原始配对包、两份设备配置、普通完整示范 `outputs/v53_study/demos_256/demos.jsonl.gz`、普通起点 `outputs/task1_starts` 和恢复包 `outputs/task1_recovery`。以下命令使用新的本地输出目录，已有目录禁止覆盖。只使用交付包时无需执行。

```sh
uv run --locked python -m scenarios.amec --out outputs/amec_export/exp/datasets/task1_v2
uv run --locked python -m scenarios.amec_demos --dataset outputs/amec_export/exp/datasets/task1_v2 --out outputs/amec_export/exp/datasets/task1_v2_il --workers 6
uv run --locked python -m scenarios.start_index --out outputs/amec_export/exp/datasets/task1_v2_starts
uv run --locked python -m unittest tests.test_amec tests.test_amec_demos tests.test_amec_episode tests.test_start_index tests.test_evaluation -v
```

## 实测边界

在隔离的 AMEC 主分支源码副本中用 Python 3.11、PyTorch 2.5.1 CPU 和 SimPy 4.1.2 联调。只替换 DES 子模块副本，未修改 AMEC 的算法代码。完整配对包已核对 11,264 份场景摘要和四个划分，独立 IL 包已核对全部 366 条轨迹，起点包已核对全部 3,232 个编号。快速检查实际采样普通、双故障和 50 片长批各 16 步，每例完成一次参数更新和断点恢复。监督学习抽取 4 条完整轨迹共 2,587 帧。普通和恢复示范分别在 1,179 秒和 789 秒接管。

原生训练命令另用独立小清单试跑。PPO 加载 AMEC 发布的配套权重，在 `train_0027_vary_pm` 上采样 32 步，触发一次加工中断，执行两次梯度更新。`validation_0000_control` 的两种工况均无损完成，共 36 片。原生 IL 用 `train_3642_vary` 和 `train_0000_control_pm` 两条示范训练，用原长验证集的 `val_long_20_2_0` 验证。1 轮和 8 轮均能完成训练、存档与闭环评估，均未整批成功。1 轮验证停滞，8 轮验证出现受阻。以上仅验证接入，未做全量训练或最终测试集性能验收。
