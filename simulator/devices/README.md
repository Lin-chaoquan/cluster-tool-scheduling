# 单体设备

[base.py](base.py) 管理共享时钟、状态起始时间和完成事件校验。设备实现分别为 [FOUP](foup.py) 库存、[EFEM](efem.py) 出入盒、[LL](ll.py) 双槽切压、[TM](tm.py) 取转放、[PM](pm.py) 加工清洁、[TBS](tbs.py) 缓冲。

跨设备归属变化交给 [transfer.py](../transfer.py) 协调。动作开始、机械完成和晶圆实际交接可能在不同时间发生。变更工时时同时验证中途观测与完成瞬间，防止失效定时器重复交接。见[设备测试](../../tests/devices/README.md)。

[项目总览](../../README.md) · [协作流程](../../CONTRIBUTING.md)
