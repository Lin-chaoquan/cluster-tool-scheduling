# 原生在线调度环境

[env.py](env.py) 是策略访问 DES 的公共接口。以下代码从根目录 Python 会话运行。

```python
from environment import ClusterToolEnv

env = ClusterToolEnv(check_invariants=True)
obs, info = env.reset()
commands = {"EFEM": ("LOAD", "single")}
env.validate_joint_action(commands)
obs, reward, done, blocked, info = env.step(commands)
```

`observe()` 与 `get_actions()` 只读现场。`get_action_requirements()` 给出同序候选的工时和预约。联合预检通过后只调用一次 step。默认按事件推进，`next_decision_at` 接收未来绝对秒数。返回后检查实际 `info["dt"]`。

用 `get_metrics()`、`get_logs()`、`get_wafer_history()` 复核结果。原生奖励为 0，策略需要自行定义奖励。详见[原生手册](../docs/task1-scheduler.md)。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
