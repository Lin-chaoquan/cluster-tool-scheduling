"""Generate a small supervised fixture with fresh labels. Never read test or stress."""

from check_recovery import DATA, ROOT, AMECDataset, episode, select_actions, choose, advance, require
from AMEC.environment.trajectory import label_step
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
from tempfile import TemporaryDirectory
import shutil


def record(ds, key, out):
    source = ds.path(key)
    row = dict(ds._row(key))
    ep = episode(source, 42)
    counts = Counter()
    dest = out / "trajectories" / (key + ".jsonl.gz")
    with gzip.open(dest, "wt", encoding="utf8") as f:
        while ep.state == "running":
            if ep.info["progress"]["status"] == "blocked":
                return None
            actions = select_actions(ep.a, ep.o, ep.info, choose)
            candidates = ep.info["candidates"]
            commands = {h: candidates[h][j]["command"] for h, j in actions.items()}
            checked, labels = label_step(ep.a, ep.info, ep.pending, commands, None, counts)
            require(checked == actions and ep.info["rules"]["PM"]["processing_fault"] == "resume", key)
            item = dict(
                trajectory_id=key,
                decision_id=ep.guard.steps,
                next_decision_at=None,
                state=ep.o,
                candidates=candidates,
                pending=sorted(ep.pending),
                processing_fault="resume",
                expert_actions=labels["expert_actions"],
                action_masks=labels["action_masks"],
            )
            f.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
            advance(ep, actions)
    m = ep.a.env.get_metrics()
    if (
        ep.state != "done"
        or not m["all_successful"]
        or m["damaged_count"]
        or m["residence_violation_count"]
        or m["fault_returns"] != m["processing_interruptions"]
        or (key.endswith("_pm") and not m["processing_interruptions"])
    ):
        return None
    row.update(
        trajectory=dest.relative_to(out).as_posix(),
        steps=ep.guard.steps,
        trajectory_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )
    return row


def generate(target):
    if target.exists():
        raise FileExistsError(target)
    ds = AMECDataset(DATA)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "sample"
        (out / "trajectories").mkdir(parents=True)
        rows = []
        for long in (False, True):
            for key in ds.ids("train", pm_faults=False):
                if (ds.metadata(key)["total_wafers"] > 25) != long:
                    continue
                pair = [record(ds, k, out) for k in (key, key + "_pm")]
                if all(pair):
                    for r in pair:
                        for name in ("config", "scenario"):
                            file = out / r[name]
                            file.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(DATA / r[name], file)
                    rows.extend(pair)
                    print(key, [r["steps"] for r in pair], flush=True)
                    break
                for k in (key, key + "_pm"):
                    (out / "trajectories" / (k + ".jsonl.gz")).unlink(missing_ok=True)
        require(len(rows) == 4, "missing successful pair")
        (out / "train_manifest.json").write_text(json.dumps(rows), encoding="utf-8")
        out.rename(target)


if __name__ == "__main__":
    generate(ROOT / "exp/datasets/task1_v2_resume_il_demo")
