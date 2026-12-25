# 模型产物管理 · 预留

按[正常场景](normal/README.md)与[故障场景](fault/README.md)区分检查点。Git 只跟踪本目录及上述子目录的 README。权重和优化器状态保存在本地或团队模型存储。

随检查点保存模型版本、代码提交、训练数据版本、特征维度、时间缩放、策略参数和验证结果。加载前核对 [RL 编码](../rl_adapter/README.md) 和模型来源。

[项目总览](../README.md) · [协作流程](../CONTRIBUTING.md)
