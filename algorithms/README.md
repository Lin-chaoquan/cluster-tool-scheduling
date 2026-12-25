# 调度策略扩展

预留 [基线](baselines/README.md)、[启发式](heuristics/README.md) 和 [强化学习](rl/README.md) 三类实现。当前只提供接入约定。

统一评测使用 `choose(obs, actor, rows, mask, prefix) -> int`。读当前头候选和条件掩码，返回允许行的 Python 整数 candidate_id。前缀包含已选头，严禁读取场景文件中的未来故障。策略仅负责选择，由 [运行器](../run_simulation.py) 联合发令。

新策略放入独立模块。实现后以 `--policy algorithms.baselines.fifo:choose` 这样的路径加载。提交时附确定性测试、失败场景和[评测](../evaluation/README.md)命令。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
