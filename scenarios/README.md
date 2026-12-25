# 场景生成与转换 · 待实现

规划将原始配方、投片计划及故障分布转换成[版本化 JSON](../data/README.md)。每批记录生成种子、来源和参数。确定性输入应可重复生成相同片号顺序与时间。

用 [make_env](../evaluation/scenario.py) 校验产物。每道工序至少一个兼容 PM，同腔故障不重叠。设备工时和 WLC 保留在[设备配置](../configs/README.md)。生成器只生成数据，不推进设备。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
