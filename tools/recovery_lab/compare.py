"""Greedy full episodes, fixed panel, no test or stress access."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path
import random
from statistics import mean
from train import AMECDataset, DEFAULT, digest, episode, prepare, require, restore, torch
from AMEC.evaluation.paired_metrics import safe
from scenarios.generate_recovery import _audit


def write(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def play(net, path, seed, label, chains):
    ep = prepare(episode(path, seed))
    _, m = ep.collect(net, ep.guard.limit, "greedy", store=False)
    events, _ = _audit(ep.a.env.get_logs(), [])
    ok = safe(m) and ep.state == "done"
    require(len(events) == m["processing_interruptions"], "inconsistent log")
    for e in events:
        if "restart_s" in e:
            e.update(
                return_s=e["returned_s"] - e["interrupt_s"],
                wait_s=e["reload_s"] - e["returned_s"],
                transport_s=e["restart_s"] - e["reload_s"],
            )
            e["gap_s"] = e["restart_s"] - e["interrupt_s"]
        chains.append(dict(arm=label, key=path.stem, **e))
    return dict(
        arm=label,
        key=path.stem,
        safe=int(ok),
        outcome=m["outcome"],
        total=m["total"],
        completed=m["completed"],
        elapsed_s=m["elapsed_s"],
        wph_zero=3600 * m["total"] / m["elapsed_s"] if ok else 0,
        hits=len(events),
        returned=m["fault_returns"],
        reopened=sum("gap_s" in e for e in events),
        damaged=m["damaged_count"],
        violations=m["residence_violation_count"],
    )


def summarize(panel, chains):
    a, b = (
        sorted((r for r in panel if r["arm"] == label), key=lambda r: r["key"])
        for label in ("before", "after")
    )
    require(
        a and [(r["key"], r["total"]) for r in a] == [(r["key"], r["total"]) for r in b],
        "unpaired comparison",
    )
    common = {x["key"] for x, y in zip(a, b) if x["safe"] and y["safe"]}
    result = dict(
        n=len(a),
        common_safe=len(common),
        lost_safe=sum(x["safe"] and not y["safe"] for x, y in zip(a, b)),
        gained_safe=sum(y["safe"] and not x["safe"] for x, y in zip(a, b)),
    )
    for rows in a, b:
        label = rows[0]["arm"]
        keys = {r["key"] for r in rows}
        gaps = sorted(e["gap_s"] for e in chains if e["arm"] == label and e["key"] in keys and "gap_s" in e)
        totals = {
            k: sum(r[k] for r in rows)
            for k in ("safe", "hits", "returned", "reopened", "damaged", "violations")
        }
        result[label] = dict(
            **totals,
            hit_cases=sum(r["hits"] > 0 for r in rows),
            unreopened=totals["hits"] - totals["reopened"],
            p95_gap_s=gaps[ceil(0.95 * len(gaps)) - 1] if gaps else None,
            common_wph=mean(r["wph_zero"] for r in rows if r["key"] in common) if common else None,
            zero_wph=mean(r["wph_zero"] for r in rows),
        )
    for k in ("common_wph", "zero_wph"):
        old, new = result["before"][k], result["after"][k]
        result[k + "_delta"] = new - old if old is not None else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("before", "after", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--train-check", action="store_true", help="only for debugging on train")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sources", type=int, default=0, help="0=all validation sources")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    torch.set_num_threads(1)
    ds = AMECDataset(a.data)
    split = "train" if a.train_check else "validation"
    keys = ds.ids(split, pm_faults=False)
    sources = sorted({ds.metadata(k)["source_id"] for k in keys})
    n = a.sources or (1 if a.train_check else len(sources))
    require(1 <= n <= len(sources), "invalid source count")
    chosen = set(random.Random(a.seed).sample(sources, n))
    ids = [k + s for k in keys if ds.metadata(k)["source_id"] in chosen for s in ("", "_pm")]
    nets = {k: restore(getattr(a, k), a.device)[0] for k in ("before", "after")}
    a.out.mkdir(exist_ok=False, parents=True)
    rows, chains = [], []
    result = dict(
        split=split,
        sources=n,
        seed=a.seed,
        mode=ds.device(ids[0])["PM"]["processing_fault"],
        manifest=digest(a.data / (split + "_manifest.json")),
        before_sha=digest(a.before),
        after_sha=digest(a.after),
        policy="greedy",
    )
    for i, k in enumerate(ids):
        for label, net in nets.items():
            rows.append(play(net, ds.path(k), a.seed, label, chains))
        print(i + 1, len(ids), k, rows[-2]["outcome"], rows[-1]["outcome"], flush=True)
    for flag, label in [(False, "normal"), (True, "fault")]:
        result[label] = summarize([r for r in rows if r["key"].endswith("_pm") == flag], chains)
    write(a.out / "runs.csv", rows, list(rows[0]))
    write(
        a.out / "interruptions.csv",
        chains,
        "arm key wafer stage pm interrupt_s returned_s reload_s restart_s restart_pm return_s wait_s transport_s gap_s".split(),
    )
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (a.out / "summary.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
