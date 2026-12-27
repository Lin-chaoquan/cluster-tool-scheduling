# 任务一可视化工作台

在仓库根目录运行 `uv sync --locked` 和 `uv run --locked python -m visualization`，访问 <http://127.0.0.1:8765/>。默认从 980 秒的演示现场开始，点击“重置”回到 0 秒。端口占用时用 `--port 8766`，按 Ctrl+C 停止服务。从“调度算法”选择并行启发式、FIFO 单片串行或 SPT 短工时优先。用可重复的 `--policy 模块:回调` 注册 Python 策略，用 `--onnx 文件路径` 注册候选打分模型。模型运行命令与特征定义见 [ONNX 协议](ONNX.md)。

- [Benchmark](http://127.0.0.1:8765/#benchmark) 显示整批至少需要的时间（理论最短用时）、相同条件下已有方案跑出的时间（已验证用时）及吞吐上限。点击“快进”，全批合格后核对差距。遇到故障时仅保留无故障参考。
- 在 [50 片算例](http://127.0.0.1:8765/?wafer_count=50#benchmark) 展开“默认 50 片”和“数据集算例”查看推算过程。点击“并行启发式原理”，拖动 PM3 剩余加工时间，观察机械臂的选择如何变化。见[优先级公式](USAGE.md#并行启发式如何选择动作)和[数据集的两种平均方式](../docs/task1-pm-v2.md#如何计算数据集的-wph-上限)。
- [数据集](http://127.0.0.1:8765/#dataset) 默认读取首版 5,120 份无故障输入和可选的[单 PM 故障包](../docs/task1-pm-faults.md)。安装 [V2](../docs/task1-pm-v2.md) 两包后用 `uv run --locked python -m visualization --pm-v2` 浏览 5,632 份输入及其单腔或双腔停机对照，含独立的“测试集 TEST”。也可用 `--dataset` 和 `--pm-dataset` 指定两个目录。点击“训练集”查看统计，点“生成算法”→“查看同源四种场景”比较实际矩阵。见[操作指南](USAGE.md#浏览生成的数据集)。

在“设备布局”输入 1～50 片可新开默认配方批次。在“数据集”按片数选择实际样本，用 `--wafer-count 50` 可同时设置默认批次和筛选初值。`--dataset` 也支持 AMEC 独立 JSON 场景目录，自带 PM 对照。见[按片数操作](USAGE.md#选择晶圆片数)。

设备监控、手动故障、甘特图、Benchmark 和日志均通过[统一环境](../environment/README.md)读取现场或发令。切换算法会从第 0 秒重跑，保留已应用的配方工时，旧运行指标可在本页对比。详见[操作与验收](USAGE.md)。

运行 `uv run --locked python -m unittest discover -s visualization -t . -v` 检查工作台。完整验证模型推理请加上 `--with onnxruntime --with onnx`。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
