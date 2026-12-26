# 设备与运行配置

[simulation.json](simulation.json) 关联设备、故障规则和默认批次。引用路径相对于入口 JSON。场景文件只传入配方、批次和故障区间，见[样本](../tests/fixtures/task1_mixed.json)。

- [device_models.json](device_models.json) 定义设备拓扑、机械工时、锁腔和驻留上限。时间单位为秒，PM 清洁工时和晶圆驻留上限分别配置。
- [fault_rules.json](fault_rules.json) 定义加工中断与清洁恢复规则。不能跳过剩余 WLC。

`LL.switch_s` 兼容原有正数（两个腔、两个方向相同），也可用 `{"pump_down": 8, "vent": 12}` 按抽真空和回气区分，或 `{"LL-A": 8, "LL-B": 12}` 按物理腔区分。各时长为正的有限秒数。`get_rules()["LL"]["switch_s"]` 按配置形式返回。独立设备字典也可直接传给 `load_config`，此时返回元组的设备路径为 None。[v5 加载器](../scenarios/README.md) 仅在每批配置副本上选择 LL、TBS 工时和加工中断方式。

修改后新建环境或 reset，在根目录运行 `uv run --locked python -m unittest tests.test_config tests.test_rotation_rules -v`。实验参数用独立副本，记录配置版本。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
