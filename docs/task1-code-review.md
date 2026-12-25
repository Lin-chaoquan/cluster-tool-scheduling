# 任务一代码审查顺序

**第一遍只跟一次交接。** 在仓库根目录运行下方命令，在调试器中找到第 45 秒 TMA 把 W01 放入 PM2 的记录。先沿步骤 1～5 查清谁发令、谁计时、谁改变晶圆归属，再用步骤 6～8 检查异常与跨层一致性。全文时间单位为秒。

```sh
uv run --locked python -m unittest tests.test_environment -v
```

## 1～5　沿单片轨迹检查正常交接

| 顺序 | 建议打开的代码 | 在调试器里核对 |
| --- | --- | --- |
| 1　确认输入 | [单片回归](../tests/single_path.py) 的 `demo_report → verify_path`，对照 [simulation.json](../configs/simulation.json) | 确认单片、配方和两台 PM。固定路线只向环境发指令，设备状态由仿真器更新。 |
| 2　初始化 | [ClusterToolEnv.reset](../environment/env.py) → [ToolTopology.from_config](../simulator/topology.py) → [ClusterToolSimulator._create_devices](../simulator/simulator.py) | 所有设备共用一个 SimPy 时钟。默认两腔初压均为大气，0 秒空退片腔自动抽真空。核对方向和端口集合后再看可选动作。 |
| 3　检查发令 | [ClusterToolEnv.step](../environment/env.py) → [get_available_actions](../simulator/constraints.py) → [validate_actions](../environment/action.py) | 分开检查可达范围、配方和当前可执行性。联合指令须先全部通过预检，若争用同一独占端口，任何一条都不能启动。 |
| 4　检查计时 | [start_action](../simulator/transfer.py) → [TM.start_place](../simulator/devices/tm.py) → [BaseDevice._transition_to](../simulator/devices/base.py) | 第 40 秒开始放片，TMA 仍持 W01，PM2 已预约。留意 `_wait_for_completion` 的版本检查，失效计时器不能重复交接。 |
| 5　检查到期 | [模拟器的 _advance 和 _process_current_time_events](../simulator/simulator.py) → [complete_robot_action](../simulator/transfer.py) → [PM.start_processing](../simulator/devices/pm.py) | 第 45 秒所有同刻事件结算后，TMA 空手、预约解除、PM2 持 W01 并开始加工。对照 [一致性检查](../simulator/invariants.py)，确认同一片只有一个物理位置。 |

**建议断点**　在 `TransferCoordinator.complete_robot_action` 入口观察 `robot.target_port_id == "PM2"`，再单步到 `ClusterToolEnv.step` 返回处看完整快照。设备回调尚未结束时，机械手可能仍在执行交接。

| 单片核对点 | 预期记录 |
| --- | --- |
| 0～45 | 15 入 LL-A，25 真空就绪，30 取出，40 对准 PM2，45 开工 |
| 45～335 | PM2 加工 45～245，250 离腔并清洁至 300。TBS-A.IN 缓冲 265～315，335 在 PM6 开工 |
| 335～692 | PM6 在 635 完工，640 离腔并清洁至 690。TBS-B.OUT 缓冲 655～657，677 入 LL-B，687 回气完成，692 回盒 |

## 6～8　用边界与并行轨迹复查

### 6　双槽与并发

读 [LL](../simulator/devices/ll.py)、[on_lock_handoff 和 _update_load_lock_cycles](../simulator/simulator.py)，对照 [双槽测试](../tests/test_lock_cycles.py)。同腔两个槽共享压力，分别核对槽号、FIFO 队首和端口预约。第二片用 `LOAD_REFILL` 时，首片取走后余片随腔回气。

再按 [paired_steps](../tests/paired_path.py) 检查混 Run 1 双片并行。用浏览器打开该次的 `index.html`，或在编辑器打开 `mix1/paired/review.txt`。用 `[W02]` 查加工、驻留和清洁区间，用 `[t=40 s]` 查同刻先后。三张阅读版 CSV 分别列出晶圆、事件和决策，`raw/` 内保留原字段和完整候选。

| 第 40 秒 | 决策步 | 重点 |
| --- | --- | --- |
| E0037 | D002 | LL-A 完成抽真空，两槽同时就绪 |
| E0038 | D002 | 控制权交还，返回的候选属于下一次决策 |
| E0039 | D003 | TMA 启动取片动作 #3，到第 45 秒 E0040 才持有 W01 |

报告默认显示当前组晶圆的事件，并隐藏控制权返回记录。点击时刻 `40` 或搜索 `t=40` 即可同时看到 E0037～E0039。点击 `#3` 可核对发令和实际取出，点 `D003` 可定位联合决策。

| 晶圆 | 首道加工 | 末道加工 | 退片槽 | 回盒 |
| --- | --- | --- | --- | ---: |
| W01 · A | PM1，60～260 | PM5，350～650 | LL-B.2 | 712 |
| W02 · B | PM2，100～300 | PM9，390～540 | LL-B.1 | 707 |

W02 的末道少用 150 秒，先进入退片腔。两片共用 692～702 的回气过程，按入腔顺序退回。这里的 712 是首对晶圆全部回盒的时刻，25 片全批工期为 9236。

### 7　故障、驻留与收尾

- [驻留边界测试](../tests/test_decimal_timing.py) 对应 [PM](../simulator/devices/pm.py) 的 `_watch_residence`。245.04 完工，275.04 实际取出仍合规，晚一个浮点刻度才判损。245.17 同刻完工和故障时先完工，再停机。
- [加工中断测试](../tests/test_fault_return.py) 对应 `PM.trigger_fault`、[Wafer.finish_fault_return](../simulator/wafer.py) 和 [reentry_ports](../simulator/constraints.py)。200 秒工序已做 80 秒，回盒后重做应为 200 秒，续作应为 120 秒。故障回盒不计良品。[末道重投测试](../tests/test_stage_two_reentry.py) 另查首道进度保留。
- [is_finished](../simulator/simulator.py) 与 [get_metrics](../environment/metrics.py) 一起看。最后一片回盒后仍须等必要清洁结束，空锁腔复位不延长工期。用 [逐片复核](../tests/official_checks.py) 核对每次离腔及清洁记录。

### 8　核对原始观测与强化学习适配器

从 [原生观测](../environment/observation.py) 读到 [RLAdapter](../rl_adapter/adapter.py)。对照 [编码表](task1-rl-adapter.md) 核对原生 W 的 29 列和适配后 28 列的映射。再读 [动作](../rl_adapter/action.py)、[条件掩码](../rl_adapter/masks.py)、[区间推进](../rl_adapter/decision.py)。运行 [轨迹对照测试](../tests/test_rl_parity.py)，逐步比较两种入口的时刻、设备和晶圆，最后比较事件、指标及未发生故障的不可见性。

## 复跑

```sh
uv run --locked python -m unittest tests.test_lock_cycles tests.test_decimal_timing tests.test_fault_return tests.test_stage_two_reentry tests.test_rl_parity -v
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m tests.run_official_examples
```

**核对依据**　[官方 QA 核对表](task1-qa-gap.md) 区分题面、官方答复和工程约定。基础双槽方向、加工故障先回盒再重做或续作来自官方答复。FIFO、EFEM 暂按单臂、提前旋转与留片补位属于工程约定。表中工期仅用于复现仓库固定轨迹。
