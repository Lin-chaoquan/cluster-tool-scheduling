"""用独立 AMEC JSON 包提供工作台的只读清单和配对场景。"""
from scenarios.amec import AMECDataset, SPLITS


class AMECCatalog:
    """浏览和预览只用普通编号，PM 版本由后端选择。"""

    def __init__(self, root, *, pm_faults=False):
        self.dataset = root if isinstance(root, AMECDataset) else AMECDataset(root)
        self.pm_faults = pm_faults

    def summary(self):
        """一对场景只显示一行，浏览清单时无需加载场景或设备。"""
        try:
            rows = [self.dataset.metadata(key) for split in SPLITS
                    for key in self.dataset.ids(split, pm_faults=False)]
        except (OSError, RuntimeError, ValueError):
            return dict(available=False, reason="AMEC V2 JSON 清单缺失或格式错误", rows=[])
        return dict(available=True, rows=rows)

    def _key(self, case_id):
        if not isinstance(case_id, str) or case_id.endswith("_pm"):
            raise ValueError("仅支持普通场景编号")
        return case_id + "_pm" if self.pm_faults else case_id

    def detail(self, case_id):
        """保持与增量包相同的工作台编号，实际文件和摘要指向选定版本。"""
        key = self._key(case_id)
        try:
            data = self.dataset.detail(key)
            return dict(self.dataset.metadata(key), id=case_id, scenario=data["scenario"])
        except (OSError, RuntimeError):
            raise ValueError("AMEC V2 场景或设备文件缺失或无法读取") from None

    def device(self, case_id):
        """只使用包内通过校验的设备，返回独立字典。"""
        try:
            return self.dataset.device(self._key(case_id))
        except (OSError, RuntimeError):
            raise ValueError("AMEC V2 设备文件缺失或无法读取") from None
