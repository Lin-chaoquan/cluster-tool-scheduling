# ClusterToolScheduling

目标是统一设备仿真和在线晶圆调度。代码以秒为单位，设备状态只由 simulator 更新。
任何策略都通过同一个环境执行。禁止泄露未来故障或放宽 WLC 来改善得分。
修改公共接口时同步 README 和测试。区分题面约束与工程假设。
从仓库根目录运行 uv run --locked python -m unittest discover -s tests -v。
当前仅任务一，未经明确要求不填充其他任务目录。
