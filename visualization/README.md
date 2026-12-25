# 设备视图与回放 · 待实现

规划设备状态图、晶圆轨迹和甘特图。实时显示通过 `env.observe()` 获取状态，以 `get_log_size()` 保存游标并用 `get_logs(start)` 增量读取。reset 后清空游标。同刻事件保留原始顺序，通过 action_id 关联发令与交接。

离线复核可先运行 `uv run --locked python -m tests.run_official_examples`。交互控制必须走[环境接口](../environment/README.md)，界面不得直接修改设备或显示未来故障。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
