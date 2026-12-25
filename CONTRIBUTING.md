# 多人协作与扩展指南

团队共用一个仓库、一套设备约束和一个评测入口。各模块负责人通过公开接口合作，尽量让一个 PR 只改变一项行为。

## 从分支到合并

仓库管理员在 GitHub 邀请成员，为开发者授予 Write。建议将 main 设为受保护分支，要求 PR、至少一位同伴批准和 regression 检查通过。仓库内的工作流只负责测试，分支保护需要在 GitHub 设置。外部成员也可以从 fork 提 PR。

```sh
git switch main
git pull --ff-only origin main
git switch -c feat/scenario-validation
uv sync --locked
# 开发并补测试
uv run --locked python -m unittest discover -s tests -v
git add evaluation/scenario.py tests/test_evaluation.py
git diff --cached --check
git commit -m "校验任务一场景输入"
git push -u origin feat/scenario-validation
```

在 GitHub 创建指向 main 的 PR，关联 Issue。示例中的分支名、文件与提交说明按实际工作替换。建议合并后删除已合并的功能分支。长期开发时可在自己的分支执行 `git fetch origin` 和 `git merge origin/main`，解决冲突后重跑测试。避免多人共用一个开发分支。

| 工作 | 修改范围 | 建议评审方 |
| --- | --- | --- |
| 设备及物理约束 | simulator、configs | 环境负责人 |
| 状态、动作、掩码 | environment、rl_adapter | 仿真与算法负责人 |
| 数据协议、导入和比较 | evaluation、tests/fixtures | 数据与算法负责人 |
| 后续数据集与生成器 | data、scenarios | 评测负责人 |
| 后续基线与训练 | algorithms/baselines、algorithms/rl | 对应算法同伴 |
| 共享依赖和验收 | pyproject.toml、uv.lock、.github | 项目维护者 |

任务一只交付公共接口和测试样本。后续任务启动后按 README 分工创建相应目录。跨模块变更先在 Issue 给出输入、输出、失败行为和兼容计划，再提交契约测试。协议有破坏性变化时升级版本并提供旧样本的处理说明。

## 数据负责人如何接入

一份 JSON 对应一个批次。复制 [两片混合配方样本](tests/fixtures/task1_mixed.json) 作为起点。保持对象键顺序，配方行和同配方进片顺序依赖输入顺序。

| version 1 字段 | 约定 |
| --- | --- |
| version | 整数 1 |
| recipes | 配方名对应 PM1～9 的九个非负工时，0 为不兼容，两道工序均需可加工 |
| batch | 唯一片号对应 [配方名, 最早释放秒数] |
| faults | 可省略。每项为 [PM 名, 故障秒, 恢复秒]，同腔区间不能重叠 |

```sh
uv run --locked python run_simulation.py --scenario tests/fixtures/task1_mixed.json
```

预期初始 `obs.F` 为 `[[1,1,0],[1,0,0]]`。在 Python 中使用 `from evaluation.scenario import make_env`，然后 `adapter = RLAdapter(make_env(path))`。每个采样进程自行构造环境。设备和 WLC 由统一配置决定。故障表仅供环境初始化，不进入策略参数。可信策略与环境同机执行，接口不能阻止恶意模块自行读盘。

后续数据集建议固定版本清单，记录样本 ID、相对路径、来源、生成参数、校验值及 train/validation/test 划分。按来源场景分组后再划分，避免同一批次的扰动版本跨集合。大型原始文件、训练权重和运行结果放在独立存储，仓库保留可追溯清单和小型测试样本。

## 算法负责人如何接入

每人独立维护可导入的 Python 模块。按 `choose(obs, actor, rows, mask, prefix) -> int` 实现策略。只在条件掩码允许的行中返回当前头的 Python 整数 candidate_id。标准输出留给报告，诊断写入 stderr。动作头顺序、等待、奖励和 PPO 轨迹见 [交接手册](docs/des-handover.md)。用模块路径加载即可，无需在共享文件中注册策略。

## 统一对比

以下命令假设团队已经提供 `team_fifo` 和 `team_ppo` 两个可信模块。可重复给出 --scenario 和 --policy，按场景与策略的笛卡尔积顺序运行。

```sh
uv run --locked python -m evaluation.benchmark --scenario tests/fixtures/task1_mixed.json --policy team_fifo:choose --policy team_ppo:choose --seed 7
```

每个组合启动一个独立 Python 进程，输出一行 JSON，包含场景、配置、策略、环境 seed、步数上限和结果。使用同一代码提交、数据版本和设备配置比较。随机策略须独立管理并记录模型版本与随机种子，环境 seed 不会自动设置算法随机数。需要保存时将标准输出重定向到本地 outputs 目录中的新文件。

- finished 表示整批结束，检查 metrics.all_successful、损坏、驻留、工期与 WPH。
- blocked、step_limit、error 分别记录受阻、步数耗尽、运行异常。任一组合未正常结束，批量命令返回 1。汇总时报告失败比例，避免只比较成功样本的平均工期。
- 快速验证公共接口可运行 `uv run --locked python -m unittest tests.test_evaluation tests.test_run_simulation -v`。
