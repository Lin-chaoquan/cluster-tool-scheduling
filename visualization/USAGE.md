# 晶圆调度仿真工作台

在仓库根目录运行以下命令，打开 <http://127.0.0.1:8765/>。服务只监听本机，按 Ctrl+C 停止。使用现有 Python 3.12 和 SimPy 环境，页面不访问外部 CDN。

```sh
uv sync --locked
uv run --locked python -m visualization
```

默认页面先用演示策略从第 0 秒调度 25 片，停在第 980 秒。此时两台 TM 都在旋转，可直接点击“运行”。要从空机开始，点击“重置”或启动时传 `--start 0`。可以通过 `--port 8766` 更换端口。

## 观察与干预

- **设备监控**。绿色表示加工，蓝色表示传输、缓冲或切压，紫色表示 WLC 清洁，橙色表示等待，灰色表示空闲，红色表示故障。悬停查看当前晶圆、工序、剩余秒数和进度。TMA、TMB 依据实际转向、取放动作和持片快照绘制。连杆长度、端口距离和伸缩轨迹为示意。鼠标点击或用 Tab 选中后按 Enter 打开详情，仿真会暂停。
- **PM1 至 PM9**。点击工艺腔可编辑各兼容配方的正数秒数。0 表示不兼容，不能通过此页面改变兼容性。应用工时会重建本页批次并清空旧记录。重置会保留已应用的工时，“还原原始配方”会恢复全部工时。操作前可以先导出旧记录。
- **手动故障**。点击“注入手动故障”在当前时刻停机，关闭详情后继续运行可观察清退和重投。再打开同一腔可解除手动故障。场景故障由环境恢复。加工中断后须实际回盒，恢复设备不会撤销中断。清洁暂停后补足剩余秒数。
- **运行控制**。单步前进到下一有效事件，倍速仅控制页面播放速度。快进分段运行到结束、受阻或 10,000 次决策上限，可中途暂停。若受阻，检查停机腔、未完成晶圆和事件日志。每个页面有独立环境，刷新将新开会话，服务保留最近使用的 16 个会话。
- **调度甘特图**。支持设备和晶圆两种排列、单片筛选、全部时段和最近时间窗口。悬停显示起止时刻、动作号和关联片号。待取占用持续到取片完成。清洁关联触发它的离腔片号，晶圆视图排除 WLC。导出 SVG 使用当前排列与筛选。
- **事件与导出**。搜索设备、片号或动作号，列表按最新事件在前显示。导出 CSV 按原始顺序保留当前搜索结果。晶圆履历 CSV 和运行报告 JSON 覆盖本批次截至当前时刻的记录，不含未来故障。生成文件由浏览器下载，原始场景与配置保持不变。

## 选择调度算法

工具栏中的“调度算法”控制当前页面的实际决策。选择后点击“运行”查看机械手和晶圆流转，或点击“快进”直接查看工期与完整甘特图。旁边的信息按钮可查看当前规则和模型接入方式。

| 算法 | 决策规则 | Python 回调 |
| --- | --- | --- |
| 并行启发式（默认演示） | 根据下游健康兼容腔数量限制在制量，优先退片和重投，提前对准临近完工的腔，轮换可用腔 | `visualization.policy:choose` |
| FIFO · 单片串行 | 系统内一次只留一片，同配方按环境队列出盒，跨配方按合法候选顺序取首项，选择首个可接片的兼容腔 | `visualization.baselines:fifo` |
| SPT · 短工时优先 | 最多两片在制。投片按首道健康兼容腔的最短加工时间选择配方，持片按当前工序的最短加工时间选择空闲腔。并列按候选顺序 | `visualization.baselines:spt` |

三种策略都遵守联合掩码、互锁、驻留、故障回盒和清洁规则。FIFO 只保证同配方的先后顺序。SPT 的比较对象是工艺腔加工秒数。两条基线的并行度也不同，比较结果同时受投片节奏和选腔规则影响。

**对比流程**。先将一种算法快进至结束，再切换到另一种算法。确认切换会清空本轮手动故障与轨迹，保留场景、预设故障、环境种子和当前配方工时，新批次在 0 秒暂停。每次切换都在 Benchmark 下方保留上一轮指标，未完成的记录会显示已用秒数和未完工状态。导出 JSON 和甘特图会标明当前算法。历史记录不跨页面刷新，若要留存完整轨迹请先导出。

**自定义策略**。启动时可重复传入 `--policy`，第一个作为默认算法。仍可切换回所有内置算法。参数只接受本机可信模块的五参数回调，网页只能选择服务已注册的选项。

```sh
uv run --locked python -m visualization --policy visualization.baselines:spt --policy visualization.baselines:fifo
```

**ONNX 模型**。服务启动时扫描 `models/` 下的单文件模型，或用可重复的 `--onnx` 额外指定文件。模型按需加载。仅运行 Python 策略时不需要推理库。用以下命令临时加载推理依赖，模型需要满足 [ONNX 候选打分协议](ONNX.md)。如果训练模型使用其他张量或需要维护隐状态，请提供适配自身模型的 Python 回调。

```sh
uv run --locked --with onnxruntime python -m visualization
```

## 场景与指标

可以用版本 1 场景、设备配置和可信的 Python 策略模块替换演示输入。指定场景或自有策略时默认从 0 秒开始。`--seed` 是环境种子，策略自行管理随机数和状态。独立页面共用 Python 进程，带模块级可变状态的自定义策略应分别启动服务。

```sh
uv run --locked python -m visualization --scenario tests/fixtures/task1_mixed.json --policy visualization.policy:choose --config configs/simulation.json --seed 0
uv run --locked python -m evaluation.benchmark --scenario tests/fixtures/task1_mixed.json --policy visualization.policy:choose --seed 0
```

在 Benchmark 页可导入第二条命令输出的 JSON Lines 文件。导入只在本页处理，支持多次追加。对比时请使用相同场景、工时、设备配置、干预条件和种子。失败记录保留在表内，未正常结束的比例仅按导入记录计算。“清空对比”只清除本页历史和导入记录，当前运行保留。

[赛题四任务一](https://amec-innov-competition.we-linkin.com/topic.html?id=6acf2f9696119457a634975c)要求调度日志、甘特图、WPH、资源利用率和总体完工时间。工作台沿用[环境统计](../environment/metrics.py)。WPH 按良品回盒数计算，PM 利用率按实际加工和实际清洁时间之和除以已用时间。工期在整批结束后给出，另看全批良品、损坏和驻留违规。TM 和 EFEM 动作占比、LL 切压或占用时间占比、TBS 槽占用时间占比是按已发生日志补充的工程统计。默认清洁 50 秒、驻留上限 30 秒，沿用加载的设备规则。

演示策略只读取公开的观测、候选和条件掩码，使用 `RLAdapter` 和 `select_actions` 下发联合动作。播放在事件间补充空等待帧，保留逐事件决策。策略为在线启发式，不能保证所有工时和故障组合都无损或可完工。正式比较仍请用 [evaluation.benchmark](../evaluation/README.md)。

## 验收

```sh
uv run --locked python -m unittest discover -s visualization -t . -v
uv run --locked --with onnxruntime --with onnx python -m unittest discover -s visualization -t . -v
uv run --locked python -m unittest tests.test_run_simulation tests.test_rl_parity -v
uv run --locked python -m unittest discover -s tests -v
```
