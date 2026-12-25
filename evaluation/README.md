# 场景加载和批量评测

[make_env](scenario.py) 读取版本 1 场景，为每次调用创建独立环境。物理规则由设备配置和 simulator 校验。以下命令可直接在根目录运行。

```sh
uv run --locked python run_simulation.py --scenario tests/fixtures/task1_mixed.json
uv run --locked python -m unittest tests.test_evaluation -v
```

接入可信策略后运行 `uv run --locked python -m evaluation.benchmark --scenario tests/fixtures/task1_mixed.json --policy my_policy:choose`。重复传入 --scenario 或 --policy 可构造多组对比。每组顺序启动独立进程，标准输出为 JSON Lines，诊断写到标准错误。

检查每行 result.status。finished 表示结束，良品另查 metrics.all_successful。blocked、step_limit、error 均保留记录且命令返回 1。比较时固定数据版本、设备配置、步数上限和策略随机种子。详见[协作指南](../CONTRIBUTING.md)。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
