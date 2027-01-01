"""独立任务一数据包的设备配置。按约定目录匹配容量与加工中断机制。"""
from hashlib import sha256
from pathlib import Path

from simulator.config import DEFAULT_CONFIG


CONFIG_SHA = {
    "device_25_10_10_50_2_resume.json": "91854a2bc3c09877101209c690b4a4615b0f7907369da4087626e0eb63e67cb2",
    "device_50_10_10_50_2_resume.json": "1a07a6e7c4b6659429e7d15f38daf610898ad534a237b8d45d74248581c318cc",
    "device_25_10_10_50_2_restart.json": "775a2e179ec618d3fe7863cabf17b1e2af5bf47dcfe4f46a044cf1b9ffca9815",
    "device_50_10_10_50_2_restart.json": "77bd2067a02056852c88fa1d31f4cf0c88c99cf646a4070c192c5bd20fcfcb8d",
}


def validate_wafer_count(n):
    if type(n) is not int or not 1 <= n <= 50:
        raise ValueError("批次须包含 1 至 50 片晶圆")
    return n


def capacity_for(n):
    return 25 if validate_wafer_count(n) <= 25 else 50


def profile(n, mode="restart"):
    if mode not in ("restart", "resume"):
        raise ValueError("未知的加工故障机制")
    suffix = "-resume" if mode == "resume" else ""
    capacity = capacity_for(n)
    return f"task1-v2-{capacity}{suffix}", f"device_{capacity}_10_10_50_2_{mode}.json"


def default_device(scenario):
    """仅在调用者未指定配置时解析。场景 JSON 仍不能指定设备路径或规则。"""
    if scenario is None or isinstance(scenario, dict):
        return DEFAULT_CONFIG
    folder = Path(scenario).parent
    if folder.parent.name != "scenarios" or not folder.name.startswith("task1-v2-"):
        return DEFAULT_CONFIG
    for size in (25, 50):
        name, config = profile(size, "resume" if folder.name.endswith("-resume") else "restart")
        if folder.name == name:
            return folder.parent.parent / "configs" / config
    raise ValueError("未知的任务一 V2 设备目录")


def checked_device(path):
    """验证并返回同一份设备字节，避免读取清单提供的任意路径。"""
    data = path.read_bytes()
    if sha256(data).hexdigest() != CONFIG_SHA.get(path.name):
        raise ValueError("任务一 V2 设备配置校验失败")
    return data
