# 工作台 ONNX 候选打分协议 v1

在仓库根目录启动。推理依赖由 uv 临时提供，普通基线仍可直接在项目原有环境中运行。

```sh
uv run --locked --with onnxruntime python -m visualization
uv run --locked --with onnxruntime python -m visualization --onnx path/to/model.onnx
```

默认从 `models/` 及子目录发现模型，也可以重复指定 `--onnx`。只使用可信的本地单文件模型，导出时将参数保存在同一个 ONNX 文件中。在工作台的调度算法下拉框选择模型。加载失败或推理异常会显示错误，不会替换成演示策略。

这是可视化工作台约定的输入输出格式。已有模型如果需要不同的张量、隐状态或动作解码，可以自行封装 `choose(obs, actor, rows, mask, prefix)`，再用 `--policy my_policy:choose` 注册。Python 模块也能直接复用此适配器，供统一评测入口加载。

```python
from pathlib import Path
from visualization.onnx_policy import load_policy

choose = load_policy(Path("models/normal/scorer.onnx"))
```

## 推理契约

模型仅接收一个 `float32[N,272]` 矩阵，返回一个 `float32[N]` 或 `float32[N,1]` 分数张量。输入输出名可自定。首维 N 必须动态，表示本次执行器的全部候选数，包含被条件掩码屏蔽的行。EFEM、TMA、TMB 逐头调用，忙碌头跳过。同一模型用于三个执行器。训练端可调用 `visualization.onnx_policy.candidate_features(obs, actor, rows, mask)` 得到 Python 矩阵，再转为 float32。

全部分数须为有限值。工作台在条件掩码允许的行中选择最高分，同分选最前行。前序头的选择通过条件掩码影响本头。实际发令仍由统一环境进行联合校验。模型无法访问未来故障表。

## 特征列

列号使用从 0 开始、右端不包含的 Python 切片。向量的时间单位与 [RLAdapter](../docs/task1-rl-adapter.md) 相同，默认将秒数除以 300。空关联以零填充。原始编号用于查表，不直接输入网络。

| 切片 | 含义 |
| --- | --- |
| `0:3` | 执行器独热，EFEM、TMA、TMB |
| `3:10` | 动作独热，LOAD、RELOAD、EXIT、PICK、ROTATE、PLACE、WAIT |
| `10:13` | 模式独热，NORMAL、LAST、REFILL |
| `13:16` | 本行条件掩码、动作工时除以时间尺度、在制片数 |
| `16:36`、`36:56` | 来源、目的地独热。先按下列 18 个资源的顺序，再接 FOUP 和 ISOLATED。WAIT 两端全零 |
| `56:59` | 全局 G，批次总片数、良品比例、当前时刻 |
| `59:87` | 用候选的 wafer_row 提取 W 行 |
| `87:105`、`105:108` | 用候选的 recipe_row 提取配方 P 与库存 F 行 |
| `108:115` | 强退、损坏、队首、重投、中断工序号、中断 PM 编号 1～9、缩放后的中断剩余工时。RELOAD 使用已回盒的重投表，重投标记为 1 |
| `115:187` | PM1～PM9，逐台拼接各 8 列 |
| `187:203` | LL-A、LL-B，各 8 列 |
| `203:211` | TBS-A.IN、TBS-A.OUT、TBS-B.IN、TBS-B.OUT，各 2 列 |
| `211:237`、`237:261`、`261:272` | TMA、TMB、EFEM 资源编码 |

## 测试

以下命令使用临时生成的线性模型验证真实 CPU 推理、掩码与错误处理。测试模型仅检查接口，不用于衡量调度效果。

```sh
uv run --locked --with onnxruntime --with onnx python -m unittest visualization.test_onnx_policy -v
```
