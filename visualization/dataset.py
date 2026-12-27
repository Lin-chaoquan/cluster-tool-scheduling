"""兼容工作台的原始导入路径，目录核验逻辑由场景加载与训练共用。"""
from scenarios.catalog import DEFAULT_ROOT, DatasetCatalog

__all__ = ["DEFAULT_ROOT", "DatasetCatalog"]
