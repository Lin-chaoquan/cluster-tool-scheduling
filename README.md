# 集束型半导体设备在线动态晶圆调度

ClusterToolScheduling · v0.1.0 · Python 3.12

四项任务共用同一套离散事件仿真。任务一提供设备状态、事件推进、调度动作和基础统计。任务二可据此生成场景、对比固定规则，任务三和四可接入正常与故障训练。任务五复用测试、日志和运行说明。

当前只交付任务一的可运行基础框架和仓库公共文件。其他任务目录为空。无需安装 Isaac Sim、SimPy、PyTorch 或 GUI 依赖。

## 从根目录运行

使用 Python 3.12 和 uv，先进入包含本文件的目录。

```sh
uv sync --locked
uv run --locked python run_simulation.py
uv run --locked python -m unittest discover -s tests -v
```

也可直接使用 Python 3.12 的标准库。

```sh
python run_simulation.py
python -m unittest discover -s tests -v
```

单片验收路径为 FOUP → LL-A → PM2 → TBS-A.IN → PM6 → TBS-B.OUT → LL-B → FOUP。运行脚本显式给出取、转、放指令，输出 JSON 到终端。预期 makespan_s 为 692、completed 为 1、wlc_count 为 0。脚本只核对一条确定的物理路径。

## 框架与分工

| 目录或文件 | 内容 | 当前状态 |
| --- | --- | --- |
| configs/device_models.json | 设备参数、状态、拓扑、位置顺序、示例配方 | 任务一 |
| simulator/device_models.py | FOUP、EFEM、LL、TM、TBS、PM、Wafer 及计时 | 任务一 |
| simulator/engine.py | Equipment 组合、设备交接、同刻事件结算和时间推进 | 任务一 |
| simulator/constraints.py | 可达性、兼容性、占用及本机动作条件 | 任务一 |
| simulator/faults.py | PM 故障区间校验与排序 | 任务一 |
| environment/env.py | ClusterToolEnv 统一入口，自动切换 LL 气压 | 任务一 |
| environment/action.py | 三个执行器的动作预检查 | 任务一 |
| environment/observation.py | 实时观测 W、P、F、resources、G | 任务一 |
| tests/ | 设备回归、环境接口、故障及配方单片验收 | 任务一 |
| run_simulation.py | 单片运行入口 | 任务一 |
| visualization/ | 设备界面、交互与甘特图 | 任务一后续，空 |
| scenarios/ | 场景生成、加载与校验 | 任务二，空 |
| algorithms/baselines/ | FIFO、SPT、最早可用 PM | 任务二，空 |
| algorithms/rl/ | 共享网络及正常、故障训练 | 任务三、四，空 |
| data/official/、train/、validation/、test/ | 四个子目录均位于 data 下 | 任务二，空 |
| models/normal/、models/fault/ | 训练权重 | 任务三、四，空 |
| evaluation/ | 批量评测及算法对比 | 共同开发，空 |
| outputs/、docs/ | 实验输出、项目文档 | 预留，空 |
| pyproject.toml、uv.lock、.python-version | 统一 Python 版本与依赖 | 公共 |
| AGENTS.md、.gitignore | 协作规范与版本控制 | 公共 |

Git 不跟踪空目录。发布 ZIP 包含全部空目录。通过 Git 获取源码后，可从根目录运行以下命令恢复空目录，不会写入占位文件。

```sh
python -c "from pathlib import Path; [Path(p).mkdir(parents=True,exist_ok=True) for p in 'scenarios algorithms/baselines algorithms/rl evaluation visualization data/official data/train data/validation data/test models/normal models/fault outputs docs'.split()]"
```

## 统一接口

业务代码从 environment 导入 ClusterToolEnv。每个实例独享设备、时钟和故障表。策略只读取观测与候选动作，不直接修改设备。

```python
from environment import ClusterToolEnv

env = ClusterToolEnv(
    recipes={"A": [200, 200, 200, 200, 300, 300, 300, 300, 300]},
    batch={"W01": ("A", 0)},
    faults=[("PM2", 100, 125)],
)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step({"EFEM": ("LOAD", "A")})
assert info["time"] == 12
print(env.get_actions())
```

- recipes 按 PM1～PM9 指定工时，单位秒，0 表示不兼容。batch 按晶圆编号指定配方和最早释放秒数。同类已释放晶圆按输入顺序选取。默认配置为 25 片 single，示例脚本显式限制为 1 片。
- reset 重新初始化。设备模型是确定性的，seed 当前仅用于记录。observe 返回现场观测，未来故障不进入观测。
- get_actions 返回 EFEM、TMA、TMB 的合法候选列表，忙碌时为空。EFEM 支持 LOAD、EXIT、WAIT。TM 支持 PICK、ROTATE、PLACE、WAIT。无目标动作用 None。
- step 接收以执行器为键的字典，先按同一快照检查所有指定动作，再执行并推进到最近事件。省略的执行器等待。空字典表示等待下个事件。没有后续事件但存在可执行动作时，主动等待会抛出 ValueError。
- step 返回观测、占位奖励 0.0、正常完成标志、阻塞截断标志和 info。info 中 dt 为实际秒数。尚未接入 Gymnasium 或任务三、四奖励。没有后续事件且无动作时返回 blocked，不能据此判定所有物理死锁。
- set_fault("PM2", True) 手动停机，False 恢复。faults 每项为 PM、故障开始秒数和恢复秒数，同腔时间区间不可重叠。同刻先结算设备动作，再处理故障。手动干预与预设事件均按时间先后生效。
- get_logs 返回动作、压力切换、故障和事件边界记录。get_metrics 返回已用时间、完成数、完成率、WPH 和已离腔的 WLC 统计。未全部成功时 makespan_s 为 null。正式评价仍需补充设备利用率和逐片历史。

## 状态与仿真假设

W 每行 29 维，只包括已启动 LOAD 且尚未回盒的正常晶圆。P 每类 9 维，recipe_row 关联 W 和 P。F 每类记录待进、已释放待进、正常回盒数。resources 含 18 项，G 为总片数、完成比例和已用时间。类别嵌入留给算法层。

单片晶圆的 `Wafer.features(now, positions, times)` 接收当前时刻、位置顺序和 PM1～PM9 的配方工时。默认配置下，返回列表按 Python 下标分为以下几段。

| 下标 | 内容 |
| --- | --- |
| `0:3` | 已完成阶段数的独热编码。完成第一阶段时为 `[0, 1, 0]` |
| `3:22` | 当前位置的独热编码，顺序与 `Equipment.positions` 一致 |
| `22:25` | 就绪等待秒数、WLC 剩余秒数、WLC 是否生效。负余量表示已超时 |
| `25:29` | 第一阶段的最短工时与兼容腔数，再接第二阶段的同两项统计 |

LL 单槽，A 初始大气，B 初始真空。A 满后抽真空、空后回大气，B 相反。EFEM 出发前检查大气态，进片 12+3 秒，退片 5 秒。TM 取、转、放分别为 5、10、5 秒。TBS 每站进退槽独立，缓冲分别 50、2 秒。PM 在取片完成后开始清洁 50 秒。WLC 从加工完成计至实际取出，超过 30 秒计违规。

加工或清洁期间故障暂停工作量，恢复后继续。完工待取期间故障不暂停驻留。机械手启动取片时清空就绪时刻 `ready`，实际取出时才清空驻留截止时刻 `deadline`。取片中发生 PM 故障时，机械手完成取片，PM 恢复后执行完整清洁。放片结束时目标 PM 故障则继续持片。完整的损坏晶圆清退、全局死锁预防、图形界面和并行训练尚未交付。

## 设备模型调用约定

以下为仿真实现约定。组合仿真由 `Equipment.advance` 在设备的 `due` 时刻结算到期事件。单独测试 LL、BufferSlot 或 PM 时，使用 `device.complete(device.due)` 结算一次当前定时动作。时刻不符或重复结算会抛出 `ValueError`，设备和晶圆状态保持不变。

直接访问设备对象的代码需更新以下字段。环境动作、观测顺序和 JSON 配置键保持不变。

| 原字段 | 当前字段 | 含义 |
| --- | --- | --- |
| `PM.index` | `PM.recipe_time_index` | 当前腔在配方工时表中的下标，PM1 对应 0 |
| `PM.frozen` | `PM.paused_remaining_s` | 暂停时保存的加工或清洁剩余秒数 |
| `BufferSlot.seconds` | `BufferSlot.buffer_duration_s` | 放片完成到槽内晶圆就绪的秒数 |
| `TM.times` | `TM.action_durations_s` | 取片、旋转、放片动作名到耗时秒数的映射 |

## 验证范围

四组赛题配方按 7 种类型分别走单片路径，工期应为两段加工时间之和加 192 秒。设备测试覆盖小数时刻交接、重复完成事件、晶圆清单绑定、损坏片分类、观测字段顺序、双机械手同时取片、混合配方兼容性、WLC 边界和故障恢复。环境测试还检查重复运行和非法动作。尚未完成四组多片混流的系统评测。
