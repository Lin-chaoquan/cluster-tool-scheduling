# 单体设备回归

每类设备有独立 test_*.py 文件，对应 [设备实现](../../simulator/devices/README.md)。根目录运行 `uv run --locked python -m unittest discover -s tests/devices -v`。

新增状态时覆盖进入条件、动作期间、完成边界和非法转换。多个设备间的晶圆归属或端口冲突另在[集成测试](../README.md)校验。

[项目总览](../../README.md) · [协作流程](../../CONTRIBUTING.md)
