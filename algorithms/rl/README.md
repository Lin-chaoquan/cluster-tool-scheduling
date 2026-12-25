# 强化学习训练 · 待实现

复用 [RLAdapter](../../rl_adapter/README.md)。本目录规划[网络](networks/README.md)、[PPO](ppo/README.md)、奖励、轨迹存储与训练入口。训练依赖由算法 PR 维护，保证纯 DES 验收可以独立运行。

并行采样时每个进程调用 `make_env(path)` 创建自己的环境与适配器。Windows 使用 spawn 和主入口保护。各环境独立推进，记录策略版本、场景及随机种子。按实际 dt 和 interval 定义奖励。`run_episode` 返回整批摘要，训练循环应自行保留逐步轨迹。

推理模块实现[公共回调](../README.md)，权重管理见[模型约定](../../models/README.md)。

[项目总览](../../README.md) · [协作流程](../../CONTRIBUTING.md)
