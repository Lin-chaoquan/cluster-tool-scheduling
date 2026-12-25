# SimPy 离散事件内核

[ClusterToolSimulator](simulator.py) 持有一套 SimPy 时钟和设备。调度方经 [ClusterToolEnv](../environment/README.md) 发令。仿真器独占设备、晶圆位置及时间的写权限。

| 调试问题 | 入口 |
| --- | --- |
| 哪些动作可执行 | [拓扑](topology.py)、[约束](constraints.py)、[端口预约与交接](transfer.py) |
| 何时完成动作 | [设备进程](devices/README.md)、[时间计算](timing.py) |
| 为何停机或受阻 | [故障](faults.py)、[进展诊断](deadlock.py) |
| 晶圆是否守恒 | [晶圆](wafer.py)、[不变量](invariants.py)、[日志](recorder.py) |

新增事件须验证同刻交接、故障、驻留边界与日志顺序。根目录运行 `uv run --locked python -m unittest tests.test_simulator tests.test_invariants -v`。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
