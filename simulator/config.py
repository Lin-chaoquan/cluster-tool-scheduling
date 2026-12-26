"""任务一配置入口。相对引用从入口文件所在目录解析。"""
import json
from copy import deepcopy
from math import isfinite
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "simulation.json"


def _read(path: Path) -> dict:
    """读取 JSON 对象，允许编辑器写入 UTF-8 BOM。"""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 的顶层须为 JSON 对象")
    return data


def validate_wafer_id(wafer_id: object, field: str) -> None:
    """配置清单与显式批次共用编号规则，合法编号保持原样。"""
    if not isinstance(wafer_id, str) or not wafer_id.strip():
        raise ValueError(f"{field} 的晶圆编号须为非空字符串")


def get_foup_wafer_ids(devices: dict) -> list[str]:
    """先验证列表和单个编号，再按输入顺序查重，避免将字符串拆片或吞掉重复项。"""
    foup = devices.get("FOUP") if isinstance(devices, dict) else None
    initial = foup.get("initial") if isinstance(foup, dict) else None
    wafer_ids = initial.get("wafer_ids") if isinstance(initial, dict) else None
    field = "FOUP.initial.wafer_ids"
    if not isinstance(wafer_ids, list) or not wafer_ids:
        raise ValueError(f"{field} 须为非空字符串列表")
    seen = set()
    for index, wafer_id in enumerate(wafer_ids):
        validate_wafer_id(wafer_id, f"{field}[{index}]")
        if wafer_id in seen:
            raise ValueError(f"{field}[{index}] 晶圆编号不能重复，{wafer_id!r} 已出现")
        seen.add(wafer_id)
    return wafer_ids


def _validate_simulation(settings: dict) -> None:
    """校验入口参数，避免把配置错误留到启动设备后才发现。"""
    for key in ("device_models", "fault_rules"):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f"{key} 须为非空文件路径")
    group = settings.get("default_batch")
    if (not isinstance(group, dict) or not isinstance(group.get("recipe"), str)
            or not group["recipe"].strip()):
        raise ValueError("default_batch.recipe 须为非空配方名称")
    release = settings["default_batch"].get("release_s")
    if type(release) not in (int, float) or not isfinite(release) or release < 0:
        raise ValueError("default_batch.release_s 须为非负有限秒数")


def load_config(path: str | Path | dict = DEFAULT_CONFIG) -> tuple[dict, dict, Path | None]:
    """返回合并后的设备配置、仿真设置和设备文件路径。

    直接传入设备 JSON 时从仓库入口补齐仿真设置和故障规则。设备文件中
    的旧版 PM 故障键仍可逐项覆盖默认值，便于复用独立配置副本。
    """
    # 数据加载器可传独立设备副本，避免多进程采样时写入共享配置或临时路径。
    if isinstance(path, dict):
        if "FOUP" not in path:
            raise ValueError("内存配置须为完整的设备配置")
        source, entry = None, deepcopy(path)
    else:
        source = Path(path).resolve()
        entry = _read(source)
    standalone = "FOUP" in entry
    settings = _read(DEFAULT_CONFIG) if standalone else entry
    base = DEFAULT_CONFIG.parent if standalone else source.parent
    _validate_simulation(settings)
    device_path = source if standalone else (base / settings["device_models"]).resolve()
    devices = entry if standalone else _read(device_path)
    get_foup_wafer_ids(devices)

    rules = _read(base / settings["fault_rules"]).get("PM")
    if not isinstance(devices.get("PM"), dict) or not isinstance(rules, dict):
        raise ValueError("设备与故障规则配置均须包含 PM 对象")
    if "residence_limit_s" not in devices["PM"]:
        raise ValueError("须配置 PM.residence_limit_s 驻留上限，WLC 清洁使用 PM.clean_s")
    if devices["LL"].setdefault("mode", "dedicated") != "dedicated":
        raise ValueError("当前 LL.mode 仅支持 dedicated 双槽分向模式，同腔混用暂未启用")
    for device, key, expected in (("LL", "capacity", 2), ("PM", "capacity", 1),
                                  ("TBS", "capacity_per_slot", 1)):
        capacity = devices[device].get(key, expected)
        if type(capacity) is not int or capacity != expected:
            raise ValueError(f"{device}.{key} 须为 {expected}")
    for key in ("processing_fault", "cleaning_fault"):
        if key not in rules:
            raise ValueError(f"故障规则缺少 PM.{key}")
        devices["PM"].setdefault(key, rules[key])
    return devices, settings, device_path
