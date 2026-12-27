"""按划分、整批片数和种子选择一批原始生产输入。"""
import json
from pathlib import Path
from random import Random

from evaluation.scenario import unique_object
from evaluation.task1_profiles import checked_device
from scenarios.amec import AMECDataset
from scenarios.catalog import DatasetCatalog

REPO = Path(__file__).resolve().parents[1]


def select_sample(root, *, split="train", wafer_count=None, pm_faults=False, seed=0):
    """返回普通编号、场景和设备副本。对照两版按相同的普通编号顺序抽取。"""
    root = Path(root)
    if AMECDataset.has_manifest(root):
        dataset = AMECDataset(root)
        ids = dataset.ids(split, wafer_count=wafer_count, pm_faults=False)
    else:
        dataset = DatasetCatalog(root, pm_faults=pm_faults)
        ids = dataset.ids(split, wafer_count=wafer_count)
    if not ids:
        size = "" if wafer_count is None else f" {wafer_count} 片的"
        raise ValueError(f"{split} 划分没有{size}匹配场景，请更改筛选条件")
    key = Random(seed).choice(sorted(ids))
    if isinstance(dataset, AMECDataset):
        row = dataset.detail(key + "_pm" if pm_faults else key)
        config = row["config"]
    else:
        row = dataset.detail(key)
        config = json.loads(checked_device(REPO / row["config"]), object_pairs_hook=unique_object)
    return key, row["scenario"], config
