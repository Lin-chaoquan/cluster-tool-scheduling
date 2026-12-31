# 任务二开发日志｜V2 续作、故障恢复训练与吞吐率复核

2026-12-30 · 基于 DES `b6b33cc` · Python 3.12，SimPy 4.1.2

本次同步从加工中断后保留剩余时间的 V2 数据集开始。仓库提供转换器、实验脚本、回归测试和复算方法。原始数据、训练权重、逐片日志和实验输出继续独立管理。已有原版 V2 的同学可以直接转换。使用原始 CSV 包时，需同时具备对应的设备配置。

## 01　补齐 Resume 数据集

[转换器](../scenarios/amec_resume.py)支持两个输入入口。以下命令从 DES 仓库根目录运行，按实际位置选择其中一条。目标目录必须尚不存在。

```powershell
# 已有 AMEC 主项目中的原版 task1_v2
python -m scenarios.amec_resume --source ../../exp/datasets/task1_v2 --out ../../exp/datasets/task1_v2_resume

# 已在 DES 根目录放好 data、outputs/task1_extra_v2 和 outputs/task1_pm_v2
python -m scenarios.amec_resume --source . --out outputs/task1_v2_resume
```

每个场景一个 JSON。索引和设备配置独立存放。普通和故障版本同用续作配置，策略无法从加工机制推断本批是否会停机。旧清单未指定机制时仍按 restart 加载。两套数据的普通场景重复，统计时只计一次。

| 划分 | 普通 | PM 故障 | 用途 |
| --- | ---: | ---: | --- |
| train | 4,096 | 4,096 | 采样、恢复现场和示范 |
| validation | 512 | 512 | 配对比较与选择参数 |
| test | 512 | 512 | 策略冻结后独立评估 |
| stress | 512 | 512 | 策略冻结后压力评估 |

- 输入检查覆盖 4,480 个来源、配对库存、配方、场景与设备摘要。两个入口分别生成 11,264 份 JSON 场景、4 份清单和 2 份设备配置。对 11,270 个文件按相对路径和 SHA-256 比较，两次重建与前期交付一致。
- [设备识别](../evaluation/task1_profiles.py)支持 25、50 片两档容量，续作目录使用 `task1-v2-25-resume` 和 `task1-v2-50-resume`。保留目录名与配置字节。若从内存字典构造环境，使用 `AMECDataset.make_env(key)` 或显式传入配套配置。
- 数据转换只做封装与校验。本轮没有使用 test、stress 做策略试验。已有早期续作补丁的工作副本应先核对本地修改，避免重复套补丁。

## 02　故障现场交接与训练

[训练指南](../tools/recovery_lab/README.md)含 PyCharm 命令、A/B/C 对照、日志字段和验证方法。PPO 依赖团队 AMEC 项目和 PyTorch，未增加 DES 的运行依赖。

1. 只由 DES 推进。受影响晶圆先回 FOUP，再重投同工序，续作沿用实际剩余秒数。训练现场通过公开观测识别，策略看不到未来停机时间或场景编号。旧 restart 快照禁止作为续作起点。
2. 专项采样覆盖中断、已回盒、允许重投且有其他选择、重投后待开工。参考规则只跑到接管点，PPO 只更新接管后当前策略产生的记录。按段截断并估计后续价值，避免跨段传递回报。
3. A 组按决策步分配 25% 普通和 75% 全程故障。B 组分配 25% 普通、25% 全程故障、50% 专项。C 组在 B 的基础上加入重投可选起点。三组使用相同初始权重、种子和采样预算。
4. 使用本地 AMEC 代码副本和测试路径配置复核。第 789 秒接管后，两片晶圆按剩余 94、160 秒开工，重复中断测试通过。随机模型两轮各 128 步，共完成 8 次优化更新。另生成 4 条训练示范、2,454 帧，用于接口检查。

从 train 抽 32 对，参考规则下恢复状态占全程 9.03%，在首次实际中断后的 64 步内占 81.25%。提前重投的规则对照中，安全完成从 24 批增至 25 批，共同成功的 24 批平均从 18.716 增至 18.778 WPH。结果仅描述这批规则试验。尚未用正式模型验证专项训练对吞吐率的影响。

## 03　审计吞吐率及上限

[审计工具](../evaluation/audit_v2_wph.py)只接收原版 restart 数据。停机窗口仅供离线核验。以下命令从 DES 根目录运行，后两项为可选的历史对照文件。cases.csv 需为同一版 restart 验证集的基准记录，字段见 `check_cases`。

```powershell
python -m evaluation.audit_v2_wph --dataset ../../exp/datasets/task1_v2 --reference outputs/task1_pm_v2_review/paired_limits.csv --cases outputs/benchmark/cases.csv
```

按良品数 × 3600 ÷ 仿真秒数复核了 8,192 条既有验证记录。7,961 条安全完成记录均未超过同批参考上限。按[原版公式说明](task1-pm-v2.md)独立复算 4,608 对训练与验证场景，计算结果与历史表一致。复算一致不构成上界可达的证明。

| 划分 | 普通逐批平均 | 重做逐批平均 | 普通合并 | 重做合并 |
| --- | ---: | ---: | ---: | ---: |
| train | 34.82 | 34.46 | 33.82 | 33.43 |
| validation | 32.36 | 31.88 | 30.10 | 29.54 |

逐批平均对每批 WPH 等权。合并口径用总片数 × 3600 ÷ 总时间。对照模型要固定场景、种子、加工机制和统计口径，报告共同安全批的吞吐率、全部批的安全完成率、损片和驻留违规。只统计成功批时，上限也应按相同编号重算。

**续作的反例。** [回归测试](../tests/test_v2_wph_audit.py)在两种场景下均算出重做工期下界 1,167 秒。第一道中断时，实际重做 1,250 秒、续作 980 秒。第二道中断时，实际重做 1,285 秒、续作 1,015 秒。两种续作均安全完成，说明按完整工序避开停机窗口的推导不能直接用于保留进度的机制。当前工具拒绝将重做公式套到续作上。续作专用上界已于次日单独实现，见[续作评测记录](task2-resume-evaluation.md)。

## 04　验收和后续工作

```powershell
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m unittest discover -s visualization -t . -v
uv run --locked --with onnx --with onnxruntime python -m unittest visualization.test_onnx_policy.RuntimeTests visualization.test_strategies.StrategyTests.test_real_onnx_selection -v
```

核心 281 项通过。工作台 54 项中 51 项首次通过，其余 3 项使用可选 ONNX 依赖补跑通过。锁文件未更改。

待团队在 AMEC 父仓库记录本次 DES 子模块版本，并用正式模型做同场景验证。如线上用 Beam 搜索，复测时还需保持搜索宽度和时间预算一致。最终评估前冻结策略及参数。

## 05　2026-12-31 更新

新增[续作工期下界](../evaluation/resume_limits.py)、[配对回放](../evaluation/replay_v2_modes.py)、[上限核查](../evaluation/audit_resume.py)与[损片诊断](../evaluation/diagnose_resume.py)。对原版工期公式仅提取共享的完整加工时刻计算，不改变原命令。仿真、策略、数据生成和训练入口保持不变。按场景适配重做和续作两种上限，不能直接用合并平均值衡量单个模型的表现。

新增验证覆盖换腔后重复中断、停机与加工完成同秒、混合配方、非整数秒下界、不同恢复机制、漏批、重复行、驻留窗口边界和测试集隔离。复现命令、测量结果和局限见[12 月 31 日评测记录](task2-resume-evaluation.md)。

## 06　2026-12-31 同臂取片保护

根据上一轮损片分析，加入[预判取片冲突的可选策略和验证报告](task2-pickup-guard.md)。在取片前、持片选择目标腔时、强退调度前分别检查剩余时间。训练和评估继续使用原始 DES。新增特征以独立矩阵返回，未改变原有观测形状。
