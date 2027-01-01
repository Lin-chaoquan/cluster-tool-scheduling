"""从原版 AMEC V2 JSON 或任务一 V2 原始目录生成独立续作包。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.task1_profiles import checked_device
from scenarios.amec import AMECDataset, SPLITS, _manifest, _paths, _prepare, export


EXPECTED = dict(train=8192, validation=1024, test=1024, stress=1024)


def _convert(source, out, full):
    _prepare(out, "resume")
    ds = AMECDataset(out)
    counts = {}
    sources = set()
    for split in SPLITS:
        rows = []
        for key in source.ids(split):
            row = source._row(key)
            if row.get("processing_fault", "restart") != "restart" or "trajectory" in row:
                raise ValueError("只接受原始 restart 场景包，请勿复用示范动作")
            path, config = _paths(key, row["n"], "resume")
            device = out / config
            if not device.exists():
                cfg = source.device(key)
                if cfg["PM"]["processing_fault"] != "restart":
                    raise ValueError("源设备加工中断机制不符")
                cfg["PM"]["processing_fault"] = "resume"
                device.write_bytes((json.dumps(cfg, indent=2) + "\n").encode())
                checked_device(device)
            (out / path).write_bytes(source.path(key).read_bytes())
            rows.append(dict(row, processing_fault="resume", scenario=path, config=config))
            sources.add(row["source_id"])
        counts[split] = len(rows)
        _manifest(out, split, rows)
        for key in ds.ids(split, pm_faults=False):
            base = ds.detail(key)["scenario"]
            fault = ds.detail(key + "_pm")["scenario"]
            if any(list(base[k].items()) != list(fault[k].items()) for k in ("batch", "recipes")):
                raise ValueError(f"配对输入不一致 {key}")
    if full and (counts != EXPECTED or len(sources) != 4480):
        raise ValueError(f"需要完整 V2 输入，当前为 {counts}，来源数 {len(sources)}")
    return counts


def generate(source, target, *, full=True):
    """在同一磁盘临时目录校验四个划分，成功后才发布。"""
    source, target = Path(source).resolve(strict=True), Path(target).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"请选择新的输出目录 {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        if not AMECDataset.has_manifest(source):
            raw = source
            source = Path(tmp) / "restart"
            export(source, repo=raw, normal=raw / "outputs/task1_extra_v2", pm=raw / "outputs/task1_pm_v2")
        out = Path(tmp) / "resume"
        counts = _convert(AMECDataset(source), out, full)
        out.rename(target)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="task1_v2 目录或含 outputs、data 的根目录")
    parser.add_argument("--out", type=Path, required=True, help="新的独立输出目录")
    args = parser.parse_args()
    print(generate(args.source, args.out))
