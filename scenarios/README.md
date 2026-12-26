# 任务一场景加载

[V5Dataset](v5_loader.py) 从[本地 v5 数据集](../data/dataset/v5/README.md)读取一个划分，按 case_id 和 mode 对齐生产与故障记录。构造时校验全表，选择记录后生成版本 1 场景和独立设备配置，调用 [evaluation.scenario.make_env](../evaluation/scenario.py)。不修改共享 JSON，不复用环境。

## 命令行检查

在项目根目录执行。第一条显示联合扰动样本，包括 FOUP、18 个资源、各配方工时和库存、片号、初始动作，再空等到 501 秒查看实际发生的通知。第二条将 LL 两列解释为两只不同锁腔的切压时长。第三条只用仓库内的小样本。

```sh
uv run --locked python -m scenarios.inspect_v5 --case train_000_joint --mode resume --wait-until 501
uv run --locked python -m scenarios.inspect_v5 --split test --case test_000_joint --mode restart --ll-layout chamber
uv run --locked python -m scenarios.inspect_v5 --root tests/fixtures/v5 --case train_000_base
```

默认 train 第一条、normal、pressure。省略 `--wait-until` 只打印初始帧。初始 LL-B 正在抽真空，便于真空侧退片。空等诊断没有发令，不会出现加工中断。命令行用于人工核对，不能把输出作为策略输入。

## Python 接入

```python
from scenarios.v5_loader import V5Dataset
from rl_adapter import RLAdapter

data = V5Dataset("train", ll_layout="pressure")
env = data.make_env("train_000_joint", mode="resume")
adapter = RLAdapter(env)
obs, info = adapter.reset(seed=0)
print(len(data), obs["recipe_ids"], obs["F"], info["rules"]["TBS"])

# 独立抽一条，或按可复现顺序逐条创建环境
sample = data.sample_env("restart", seed=42)
for case_id, episode in data.iter_envs("normal", shuffle_seed=42):
    print(case_id, episode.get_rules()["batch_recipe_ids"])
    break
```

- `split` 可取 train、validation、test。可用 `root=` 指向含 pool、events 的目录，或用 `data.case_ids` 查看当前划分编号。每个实例只加载一个划分。抽样种子与环境 reset 种子相互独立。固定 seed 重复抽样会得到同一编号。
- `normal` 不注入故障。此时规则里仍可能显示默认 restart，表示发生加工中断时的处理方式。`restart` 和 `resume` 注入配对故障。中断后均先回 FOUP，再重做或续作。清洁中断始终补足剩余工时。只把标准观测与动作接口交给策略。
- `ll_layout="pressure"` 采用 [抽真空, 回气]，`"chamber"` 采用 [LL-A, LL-B] 且同一腔正反切换等时。TBS 两站均用 [IN, OUT]。0 秒全释放，按 recipe_counts 原顺序分配 W01 起的片号。编号不强制跨配方出片顺序。
- 错误划分、模式、LL 解释、配方、数量、区间、缺失配对或重复键抛出 ValueError。未知 case_id 抛出 KeyError。文件不存在抛出 FileNotFoundError。未引入 PyTorch 依赖。
- 运行 `uv run --locked python -m unittest tests.test_v5_loader tests.test_evaluation -v` 验证小样本，有本地全量数据时运行 `uv run --locked python -m tests.check_v5`。后者仅针对冻结的 v5 数据，逐一校验清单和 1000 秒内的故障、恢复。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
