# 场景加载和批量评测

[原版离线 WPH 复核](../docs/task2-resume.md)只用于 V2 restart。续作用 `python -m evaluation.audit_resume --dataset ../../exp/datasets/task1_v2_resume`。配对回放和损片核查参见[续作评测记录](../docs/task2-resume-evaluation.md)。两种上限仅供离线比较。

[同臂取片保护](../docs/task2-pickup-guard.md)可用 `python -m evaluation.replay_pickup --dataset ../../exp/datasets/task1_v2_resume --split train --out outputs/guard_train` 在 32 批训练样本上对照 REF 与 GUARD。单独指定 validation 时使用完整验证集。

`make_env(wafer_count=N)` 新建 1～50 片的默认配方批次。默认设备的 FOUP 容量取 25 或 50，显式配置的容量不变。`make_env(scenario, wafer_count=N)` 对固定输入只核对片数。对清单按划分、片数、种子抽取场景，可用 `run_simulation.py --dataset 目录 --split train --wafer-count 50 --seed 0`。见[命令行示例](../README.md#按晶圆片数接入数据集)。

[独立 V2 数据包](../docs/task1-amec.md)支持只传入场景文件路径。未显式给出 `config` 时，`scenarios/task1-v2-25/`、`scenarios/task1-v2-50/` 及对应的 `task1-v2-25-resume/`、`task1-v2-50-resume/` 下的文件按所在目录匹配包内固定的 `configs/device_*.json`。校验容量和设备摘要，缺文件或配置改变时拒绝启动。普通文件和内存字典沿用默认设备，显式 `config` 优先。`run_simulation.py` 和 `evaluation.benchmark` 遵循同一规则。

Python 的 `make_env(scenario, config=...)` 支持版本 1 场景文件及同结构字典，config 可传独立设备字典。两者分别校验，场景字段不能覆盖设备配置。调用后修改输入字典不会影响已建环境的 reset。命令行仍使用文件路径。批量 JSON 的加载和抽样见 [v5 指南](../scenarios/README.md)。

[make_env](scenario.py) 读取版本 1 场景，为每次调用创建独立环境。物理规则由设备配置和 simulator 校验。以下命令可直接在根目录运行。

```sh
uv run --locked python run_simulation.py --scenario tests/fixtures/task1_mixed.json
uv run --locked python -m unittest tests.test_evaluation -v
```

接入可信策略后运行 `uv run --locked python -m evaluation.benchmark --scenario tests/fixtures/task1_mixed.json --policy my_policy:choose`。重复传入 --scenario 或 --policy 可构造多组对比。每组顺序启动独立进程，标准输出为 JSON Lines，诊断写到标准错误。

检查每行 result.status。finished 表示结束，良品另查 metrics.all_successful。blocked、step_limit、error 均保留记录且命令返回 1。比较时固定数据版本、设备配置、步数上限和策略随机种子。详见[协作指南](../CONTRIBUTING.md)。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
