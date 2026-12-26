"""从 v5 加载一批并核对 DES 初始状态。可选空等到给定时刻，查看已发生的故障。"""
import argparse
from math import isfinite

from .v5_loader import LL_LAYOUTS, MODES, ROOT, SPLITS, V5Dataset


def print_frame(env):
    obs, rules = env.observe(), env.get_rules()
    devices, sim = obs["devices"], env.simulator
    print(f"time={obs['G'][2]}s  progress={env.get_progress()['status']}  "
          f"resources={len(obs['resources'])}  WIP={len(obs['W'])}  reserved={obs['reserved']}")
    box = devices["FOUP"]
    print(f"FOUP      {box['state']}  resident={box['resident_count']}/{box['capacity']}  "
          f"waiting={box['waiting_count']}  finished={box['finished_count']}  "
          f"damaged={box['damaged_count']}  reentry={box['reentry_wafer_ids']}")
    print("Recipes   PM1..PM9 (s, 0=incompatible)    F=[waiting, released, good]")
    for name, times in zip(rules["recipe_ids"], obs["P"], strict=True):
        print(f"  {name:<7} {list(times)}  F={obs['F'][name]}")
    print("Batch     " + " ".join(f"{wid}={r}@{t}s" for wid, (r, t) in env.batch.items()))
    arm = sim.efem
    print(f"EFEM      {devices['EFEM']['state']}  load={arm.load_duration_s}s "
          f"({arm.transport_duration_s}+{arm.placement_duration_s})  unload={arm.unload_duration_s}s")
    for name, lock in sim.load_locks.items():
        d = devices[name]
        print(f"{name:<9} {d['state']}  {d['direction']}  slots={d['wafer_count']}/{d['capacity']}  "
              f"pump_down={lock.pump_down_s}s  vent={lock.vent_s}s  remaining={d['remaining_time_s']}s")
    tm = rules["TM"]
    for name in ("TMA", "TMB"):
        d = devices[name]
        print(f"{name:<9} {d['state']}  facing={d['facing_port_id']}  held={d['held_wafer_id']}  "
              f"pick/rotate/place={tm['pick_s']}/{tm['rotate_s']}/{tm['place_s']}s")
    for station in sim.buffer_stations.values():
        for slot in station.slots.values():
            d = devices[slot.device_id]
            print(f"{slot.device_id:<9} {d['state']}  buffer={slot.buffer_duration_s}s  "
                  f"wafer={d['current_wafer_id']}")
    pm = rules["PM"]
    print(f"PM rules  WLC={pm['clean_s']}s  residence_limit={pm['residence_limit_s']}s  "
          f"processing_fault={pm['processing_fault']}  cleaning_fault={pm['cleaning_fault']}")
    for i, name in enumerate(sim.topology.process_module_ids):
        d = devices[name]
        active = " ".join(f"{r}={t[i]}s" for r, t in env.recipes.items() if t[i])
        print(f"{name:<9} {d['state']}  faulted={d['is_faulted']}  wafer={d['current_wafer_id']}  "
              f"compatible={active or '-'}")
    for actor, rows in env.get_actions().items():
        print(f"{actor} actions ({len(rows)})  " + " ".join(
            f"{a}({target})" if target else a for a, target in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--case", help="case_id，默认当前划分第一条")
    parser.add_argument("--mode", choices=MODES, default="normal")
    parser.add_argument("--ll-layout", choices=LL_LAYOUTS, default="pressure")
    parser.add_argument("--wait-until", type=float, help="仅诊断，空等至绝对秒数，不下发生产指令")
    args = parser.parse_args(argv)
    if args.wait_until is not None and not (isfinite(args.wait_until) and args.wait_until > 0):
        parser.error("--wait-until 须为正的有限秒数")
    try:
        data = V5Dataset(args.split, root=args.root, ll_layout=args.ll_layout)
        cid = args.case if args.case is not None else data.case_ids[0]
        env = data.make_env(cid, args.mode)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"无法加载 {args.split} 场景 {error}")
    print(f"v5  split={data.split}  cases={len(data)}  case={cid}  mode={args.mode}  ll_layout={args.ll_layout}")
    print_frame(env)
    if args.wait_until is not None:
        print("Idle diagnostic (no dispatch)")
        while True:
            _, _, _, _, info = env.step({}, next_decision_at=args.wait_until)
            failed = [name for name, d in env.observe()["devices"].items() if d.get("is_faulted")]
            print(f"t={info['time']:g}s  reason={info['reason']}  faulted={failed}")
            if info["time"] >= args.wait_until:
                break


if __name__ == "__main__":
    main()
