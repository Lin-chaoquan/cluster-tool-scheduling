# AMEC 故障恢复训练实验｜任务二交给任务三

先用当前最好的完整 PPO 模型做小规模对照。目的是验证从中断现场开始多练，能否减少等待、保住正常场景吞吐率。脚本没有附带团队权重，运行结果不代表带 Beam 搜索的正式策略成绩。

## 1　安装和自检

在 AMEC 根目录打开 PyCharm 终端，使用团队的 Python 3.12 训练环境。需要 AMEC 代码、exp/configs/common.yaml、PyTorch 和本版 DES 子模块。训练脚本只调用外部 AMEC 接口，DES 本身无需安装 PyTorch。

如果已有 exp/datasets/task1_v2_resume，直接做自检。只有 task1_v2 时，先在 AMEC 根目录执行以下 PowerShell 命令。转换目标必须是新目录，原数据保持不变。更新后的 DES 已内置续作路径支持，无需重复安装旧补丁。

```powershell
Push-Location DES/cluster-tool-scheduling
python -m scenarios.amec_resume --source ../../exp/datasets/task1_v2 --out ../../exp/datasets/task1_v2_resume
Pop-Location
```

每次实验都要指定新的输出目录。用以下命令检查输入和训练流程。

```powershell
python DES/cluster-tool-scheduling/tools/recovery_lab/check.py
python DES/cluster-tool-scheduling/tools/recovery_lab/train.py --smoke --steps 128 --window 32 --epochs 1 --iterations 2 --out exp/recovery_smoke
```

如果没有完整权重，可以先做本节和第 7 节。第 7 节的两个脚本只依赖已配置续作的 DES 和相关 Python 依赖。

第一条应看到 W04 剩 94 秒、W05 剩 160 秒，最后显示 PASS。第二条只检查随机网络能否采样与更新。看到两行 active 和 updates，且 exp/recovery_smoke/training.jsonl 每轮 changed 为 true 即完成。随机网络可能损片或停滞，不能用它衡量策略优劣。需要检查从 789 秒接管和重复中断时，可继续运行第一条命令。第二条命令在 train 中重新生成一对短批和一对长批的行为克隆示范，目标目录为 exp/datasets/task1_v2_resume_il_demo，已有目录时会停止。

```powershell
python DES/cluster-tool-scheduling/tools/recovery_lab/check_recovery.py
python DES/cluster-tool-scheduling/tools/recovery_lab/il_demo.py
```

## 2　训练时到底给模型什么

* 默认读 exp/datasets/task1_v2_resume 的 4096 对 train。普通与故障两路从空机开始，各自跨轮延续 DES。两路分别打乱，不要求同一轮内出现同一编号。第三路随机抽训练故障场景，用参考规则逐步运行至当前观测出现实际中断、已回盒待重投、已重投待开工之一。目标阶段抽取权重为 2:1:1，未出现则跳过重抽。只有接管后的当前策略动作参与 PPO，不能拿旧动作冒充新模型采样。
* 接管现场由任务一 DES 保持，不做第二次 reset。模型用原有候选动作、合法掩码、wafer_extra 和 reentry 通道，不读取未来停机时刻、文件名、案例编号或整份故障计划。要学会处理有驻留期限的其他晶圆，安排故障片回 FOUP、重投并选择可用兼容腔。若兼容 PM 全坏，等待可用期间继续处理其他合法任务。实际续作秒数由 DES 保证。
* 默认每轮 256 个联合决策步。64 个普通、64 个全程故障、128 个恢复专项。专项每段最多 64 步，真终止结束，截断用下一状态价值估计后续收益。每段独立算 GAE。64 步不是 64 秒，也不保证覆盖完整恢复。正常和全程故障流下一轮继续。
* 首轮沿用 AMEC 奖励。每个时间区间按完片数加分，每完成一道工序加 0.2，减去经过秒数 / 600、驻留超时秒数 / 60、损片数和阻塞罚分 2。回盒、重投不单独加奖，避免重复操作刷分。沿用 optimizer_for 冻结编码主干，Actor、adjust 和 repair 用 1e-5，g 和 Critic 用 3e-5。暂不同时改奖励与模型结构。
* 不要混用旧 restart 轨迹和 resume 续作状态。train_PPO 的 --resume 仅表示恢复训练断点。task1_v2_resume_il_demo 只有四条示范，只适合接口检查。

## 3　从同一份完整检查点跑对照

把第一行改成任务三实际的 amec-ppo-v1 完整权重位置。纯 Beam、独立 Actor、Critic 或 IL 权重不能直接传入。若部署用 Beam 加网络打分，在验证中还要把前后网络放回同一 Beam 程序，用相同搜索宽度、时间预算、随机种子与停机机制复测。纯 Beam 可以直接在相同配对场景跑规则对照，不适用这里的梯度更新。

```powershell
$ck = "exp/models/best_ppo.pt"
python DES/cluster-tool-scheduling/tools/recovery_lab/train.py --checkpoint $ck --focus 0 --seed 42 --out exp/recovery_A
python DES/cluster-tool-scheduling/tools/recovery_lab/train.py --checkpoint $ck --focus 2 --seed 42 --out exp/recovery_B
```

两组均为 20 轮 × 256 步，每轮最多 2 遍 PPO，minibatch 32。A 组普通 25%、全程故障 75%，B 组普通 25%、全程故障 25%、专项 50%。按采样步控制预算，专项预跑会额外耗时，实际可选动作数和 KL 提前停止可能令优化次数不同。可在两条命令同时加 --device cuda。默认 CPU。默认温度 uniform25，可按原训练参数对两组一起调整。每 5 轮保存一次，输出可用于推理和新一轮微调，不保存优化器或未结束的仿真现场。

plan.json 记录权重和训练清单摘要、超参数与配比。training.jsonl 每行一轮，active 是恢复状态步数，active_choices 进一步要求至少一个执行器有多个合法选项。查看 segments.focus 的 phase、steps、damaged、violations。interrupted 只计接管后新发生的中断，开始时已中断不再记一次。重点看模型有没有练到可选的动作，不能用 loss 或短片段 WPH 判断整批性能。

## 4　同场景验证

```powershell
python DES/cluster-tool-scheduling/tools/recovery_lab/compare.py --before exp/recovery_A/iter_0020.pt --after exp/recovery_B/iter_0020.pt --sources 8 --out exp/check_AB
python DES/cluster-tool-scheduling/tools/recovery_lab/compare.py --before $ck --after exp/recovery_B/iter_0020.pt --sources 8 --out exp/check_original_B
```

默认从 validation 随机抽来源，保留每个来源全部变体和配对。上面两条固定抽 8 个来源。删掉 --sources 8 并换新输出目录即可做全部 512 对验证。--train-check 仅用于查训练接口。训练和验证脚本没有 test、stress 入口，冻结参数后再用团队最终评估程序。推荐在扩大实验前固定候选模型，对种子 42、43、44 分别复核。20 轮只是小试，不能代表已收敛。

* summary.json 将 normal 和 fault 分开。safe 表示整批成功、无损片、无驻留违规。lost_safe 是原先成功而新模型失败的场景数。common_wph 是两组都安全完成的相同场景逐批 WPH 的算术平均，每批 WPH = 3600 × 完片数 / 整批秒数。交集为空则为 null。zero_wph 把非安全完成场景按 0 计入全部场景平均，是内部防止挑样本的辅助指标。delta 均为后减前。两项指标都不替代官方评分。
* runs.csv 保留所有成功和失败。故障计划不一定打断在制品，hit_cases 和 hits 分别记录实际命中的批数与中断次数。不得只选命中批比较吞吐率，改变策略也会改变命中概率。
* interruptions.csv 逐次记录回盒、重投、同工序重新开工，时间单位秒。restart_s 代表再次开工的时刻，续作和重做都用该列。p95_gap_s 为已重新开工事件的中断至开工耗时第 95 百分位，同时看 unreopened，避免遗漏未恢复的晶圆。连续中断分开统计。
* 建议先要求故障安全完成率不降、损片与违规不增，检查是否丢掉曾经成功的批次。再看故障 zero_wph 与 common_wph 能否一起改善，正常场景相对原模型平均 WPH 降幅先控制在 2% 以内。这是实验建议。若正常退化，试 --focus 1，配比变成 25% / 50% / 25%。若专项表现好但整批不改善，检查参考规则和实际策略的接管现场差异，并增加全程故障训练。

## 5　专门练重投决策

先跑 A、B，再用同一个初始权重加一组 C。若预算只能做两组，建议先做 A 和 C。此时第一条比较命令请把 recovery_B 换成 recovery_A，输出目录改成 check_AC。

```powershell
python DES/cluster-tool-scheduling/tools/recovery_lab/train.py --checkpoint $ck --focus 2 --reload-choice --seed 42 --out exp/recovery_C
python DES/cluster-tool-scheduling/tools/recovery_lab/compare.py --before exp/recovery_B/iter_0020.pt --after exp/recovery_C/iter_0020.pt --sources 8 --out exp/check_BC
python DES/cluster-tool-scheduling/tools/recovery_lab/compare.py --before $ck --after exp/recovery_C/iter_0020.pt --sources 8 --out exp/check_original_C
```

C 的专项片段随机选择四种起点，各占目标抽样概率的 1/4。分别是必须回盒、已经回盒、EFEM 当前可选 RELOAD 且还有其他合法动作、已重投尚未再次加工。若某类状态没出现就重抽，实际比例看日志 target。choice 只选现场，模型仍然可以选择暂缓。先保护临近驻留上限的在制品，再比较重投、继续新投或等待的机会成本。

例子来自 train_0001_control_pm。按参考规则推进到 278 秒，模型可以在包含 RELOAD 的多个合法动作间选择。此时只提供当前状态。训练奖励仍来自后续 DES 结果。不要把“将来会停几秒”或“这片在参考轨迹里等了多久”当输入。第二阶段中断的晶圆重投后应回到第二阶段，剩余时间由现场给出。

## 6　旧 restart 快照怎么用

旧数据包 task1_recovery 有 702 个起点，recovery_plus 有 491 个。RL52 与 recovery_plus 的 491 个起点重复。按来源和快照摘要去重后共 1193 个。本实现只取包含中断、回盒或重投阶段的 686 个起点，覆盖 165 个来源。先均匀抽来源，再在来源内抽起点。脚本检查训练集编号、场景及设备配置摘要。只在已有原版 task1_v2 和以下快照目录时用这条命令，路径按实际位置改。

```powershell
$des = "DES/cluster-tool-scheduling/outputs"
python DES/cluster-tool-scheduling/tools/recovery_lab/train.py --checkpoint $ck --data exp/datasets/task1_v2 --starts "$des/task1_recovery" "$des/recovery_plus" --focus 2 --out exp/restart_B
```

评估同样指定 --data exp/datasets/task1_v2。没有旧快照可去掉 --starts 及其路径，使用实时推进。--reload-choice 只支持实时推进。restart 与 resume 分别训练和报告，比较时每组都保持相同加工机制。不要把两包重复普通样本当成两倍数据。

## 7　复现实测分析

```powershell
python DES/cluster-tool-scheduling/tools/recovery_lab/coverage_probe.py --out exp/coverage.csv
python DES/cluster-tool-scheduling/tools/recovery_lab/reload_probe.py --out exp/priority.csv
```

第一条从 train 按随机种子 2026 抽 32 对，DES 种子 42，运行任务一 visualization.policy.choose。coverage.csv 是每批结果，coverage_chains.csv 是每次中断记录。第二条只跑同一批中带故障的 32 例，对比参考规则和保留退片优先、其余情况下有合法 RELOAD 就提前重投的规则。全程不看未来停机。若实际策略是 Beam 或 PPO，这组规则结果不能代替该策略实测。

恢复态指待回盒、已回盒等待或重投后尚未再次开工。参考规则下全程 50731 步中 4579 步处于恢复态，占 9.03%。单看故障场景为 4579 / 26058，约 17.57%。只截取每个故障场景首次实际中断开始的 64 步，1664 / 2048 处于恢复态，占 81.25%。以上都含等待步和只有一种合法动作的步数，不能推算 WPH。参考规则本身有损片，覆盖统计保留全部轨迹。

50 次实际中断均重新开工。按中断事件累加的 40065 片秒中，回盒占 3287，回盒到重投占 30449，重投到再次开工占 6329。等待重投中位数 70 秒，8 次超过 1000 秒。28 次在首次合法机会之后才发出重投。各事件从回盒至首次可重投共 1608 片秒，从首次机会至实际发令共 28841 片秒。后者包含之后暂时不可行的时段。晶圆等待可以重叠，不可视作整批可节省的时间。approx_steps 按公开决策时刻近似计数，37/50 在 64 步范围内重新开工。长等待场景仍需要全程训练。

## 8　已做的检查与适用范围

Python 3.12、CPU，使用本地 AMEC 代码副本、任务一 DES 续作补丁和测试用路径配置。未使用团队正式权重。check.py 实测通过续作秒数、错误快照拒绝、GAE 不跨段及共同安全样本统计。默认 resume 和旧 restart 现场都用随机网络跑通过 PPO 更新。C 组另用 --smoke --reload-choice --seed 43 --iterations 2 --epochs 1 试跑，四种专项起点均采到，256 个专项步中 249 步至少一个执行器有多个合法选项，两轮共 16 次优化更新。随机初始完整模型也已跑通 A、B 保存与回读，训练集一对场景的贪心回测都停滞，未得到有效速度结论。没有使用 test 或 stress。

## 9　提前重投的规则对照结果

在第 7 节的同一批 32 个训练故障场景中，原参考规则与尝试提前重投的规则各运行一次。相同的参考组回读后，32 组的中断、损片数与覆盖检查逐批一致。两个规则均发生 50 次中断，均重新开工，均无阻塞。提前重投在 18 批里共更改 24 次动作。

| 指标 | 参考规则 | 退片优先，其次尽早重投 |
|---|---:|---:|
| 安全完成批数 | 24 / 32 | 25 / 32 |
| 损片数 | 29 | 26 |
| 驻留违规数 | 29 | 26 |
| 两边都安全的 24 批平均 WPH | 18.716 | 18.778 |
| 失败批按零计的 32 批平均 WPH | 14.037 | 14.613 |

共同安全的 24 批中，6 批更快，3 批更慢，15 批相同。最快节约 398 秒，最慢多用 471 秒。平均速度只提高约 0.33%，失败计零口径约提高 4.10%，主要收益来自多完成一批。建议让模型学习什么时候重投，并保留全程故障训练。样本来自训练集，规模小且参考规则不同于团队算法，无法据此预测正式策略的增益。

## 10　同臂取片风险

[接入与复现实验](../../docs/task2-pickup-guard.md)提供独立的 REF 保护规则和八列候选动作特征，涵盖两只机械臂。默认训练入口和现有权重保持不变。风险特征在策略采样前使用，原条件掩码和联合动作检查继续生效。
