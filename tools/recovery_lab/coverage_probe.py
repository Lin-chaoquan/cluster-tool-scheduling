"""Compare recovery state frequency on the same reference trajectories, train only."""

from pathlib import Path
import csv, random, argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from lab_paths import ROOT
from scenarios.amec import AMECDataset
from run_simulation import RLAdapter, select_actions
from visualization.policy import choose
from scenarios.generate_recovery import _audit
from bisect import bisect_left


def recovery(obs):
    return bool(obs["reentry"] or any(w["interrupted_stage"] is not None for w in obs["W_extra"]))


@lru_cache(None)
def dataset(path):
    return AMECDataset(path)


def measure(job):
    root, k = job
    ds = dataset(root)
    env = ds.make_env(k)
    a = RLAdapter(env)
    o, info = a.reset(seed=42)
    if info["rules"]["PM"]["processing_fault"] != "resume":
        raise ValueError("Need V2 resume")
    flags = []
    times = []
    legal = {}

    def watch(obs, actor, rows, mask, prefix):
        selected = choose(obs, actor, rows, mask, prefix)
        if actor == "EFEM":
            for row, ok in zip(rows, mask):
                if ok and row["action_type"] == "RELOAD":
                    legal.setdefault(row["command"][1], set()).add(obs["time_s"])
        return selected

    for _ in range(3400):
        if info["progress"]["status"] == "blocked":
            break
        times.append(info["time"])
        flags.append(int(recovery(o)))
        sel = select_actions(a, o, info, watch)
        o, _, done, blocked, info = a.step(sel)
        if done or blocked:
            break
    else:
        raise RuntimeError(k)
    j = flags.index(1) if 1 in flags else len(flags)
    window = flags[j : j + 64]
    m = env.get_metrics()
    chains, _ = _audit(env.get_logs(), [])
    if len(chains) != m["processing_interruptions"]:
        raise RuntimeError("missing chain")
    details = []
    for c in chains:
        v = [c.get(t) for t in ("interrupt_s", "returned_s", "reload_s", "restart_s")]

        def span(left, right):
            return right - left if left is not None and right is not None else None

        start = bisect_left(times, v[0])
        end = bisect_left(times, v[-1]) if v[-1] is not None else None
        options = sorted(
            t
            for t in legal.get(c["wafer"], [])
            if v[1] is not None and v[1] <= t and (v[2] is None or t <= v[2])
        )
        if v[2] is not None and (not options or options[-1] != v[2]):
            raise RuntimeError("missing legal reload")
        first = options[0] if options else None
        details.append(
            dict(
                key=k,
                wafer=c["wafer"],
                stage=c["stage"],
                pm=c["pm"],
                interrupt_s=v[0],
                returned_s=v[1],
                reload_s=v[2],
                restart_s=v[3],
                return_s=span(*v[:2]),
                wait_s=span(*v[1:3]),
                transport_s=span(*v[2:]),
                gap_s=span(v[0], v[3]),
                approx_steps=span(start, end),
                first_legal_s=first,
                until_legal_s=span(v[1], first),
                after_legal_s=span(first, v[2]),
                skipped_times=sum(1 for t in options if v[2] is None or t < v[2]),
            )
        )
    return dict(
        key=k,
        pm=int(k.endswith("_pm")),
        steps=len(flags),
        active=sum(flags),
        first=j if window else "",
        window=len(window),
        active_window=sum(window),
        hits=m["processing_interruptions"],
        damaged=m["damaged_count"],
    ), details


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "exp/datasets/task1_v2_resume")
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("coverage.csv"))
    args = p.parse_args()
    keys = random.Random(2026).sample(dataset(args.dataset).ids("train", pm_faults=False), args.pairs)
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(measure, [(args.dataset, k + s) for k in keys for s in ("", "_pm")]))
    rows = [v[0] for v in results]
    details = [r for _, c in results for r in c]
    if details:
        with args.out.with_name(args.out.stem + "_chains.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(details[0]))
            w.writeheader()
            w.writerows(details)
    with args.out.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for label, sub in [("paired", rows), ("fault", [r for r in rows if r["pm"]])]:
        print(
            label,
            len(sub),
            sum(bool(r["window"]) for r in sub),
            "hits",
            sum(r["hits"] for r in sub),
            {k: sum(r[k] for r in sub) for k in ["steps", "active", "window", "active_window", "damaged"]},
        )
