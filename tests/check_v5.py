"""本地全量验收。使用冻结清单和两套 LL 解释，检查配置及空等期间的实际通知。"""
import hashlib
import json
from collections import Counter

from scenarios.v5_loader import LL_LAYOUTS, MODES, ROOT, SPLITS, V5Dataset
from tests.test_batch_validation import CASES


def verify(env, row, fault, mode, layout):
    cid = row["case_id"]
    obs = env.observe()
    rules = env.get_rules()
    if (len(obs["resources"]) != 18 or obs["devices"]["FOUP"]["resident_count"] != row["total_wafers"]
            or obs["F"] != {k: [v, v, 0] for k, v in row["recipe_counts"].items()}
            or rules["PM"]["clean_s"] != 50 or rules["PM"]["residence_limit_s"] != 30
            or rules["PM"]["cleaning_fault"] != "resume"
            or rules["PM"]["processing_fault"] != ("restart" if mode == "normal" else mode)):
        raise ValueError(f"{cid} {mode} 库存或设备规则错误")
    for name, r in row["recipes"].items():
        expected = [r["stage1_time"] if i in r["stage1_pm"] else
                    r["stage2_time"] if i in r["stage2_pm"] else 0 for i in range(1, 10)]
        if env.recipes[name] != expected:
            raise ValueError(f"{cid} {name} 配方不符")
    for i, name in enumerate(("LL-A", "LL-B")):
        lock = env.simulator.load_locks[name]
        expected = row["ll_s"] if layout == "pressure" else [row["ll_s"][i]] * 2
        if [lock.pump_down_s, lock.vent_s] != expected:
            raise ValueError(f"{cid} {name} 切压配置错误")
    for station in env.simulator.buffer_stations.values():
        if [station.slots[k].buffer_duration_s for k in ("IN", "OUT")] != row["tbs_s"]:
            raise ValueError(f"{cid} TBS 工时错误")
    # 不向策略提供时刻。对冻结版的所有记录统一空等至 1000 秒，期间可能多次提前返回。
    while env.step({}, next_decision_at=1000)[-1]["time"] < 1000:
        pass
    observed = [(e["event"], e["time"], e["device_id"]) for e in env.get_logs()
                if e["event"] in ("fault", "recovery")]
    pm = f"PM{fault['pm']}"
    expected = [] if mode == "normal" else [
        ("fault", fault["start_s"], pm), ("recovery", fault["end_s"], pm)]
    if observed != expected:
        raise ValueError(f"{cid} {mode} 故障回放不符 {observed}")


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        path = ROOT / name
        if name.startswith("raw/") and not path.exists():
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} 校验和不符")
    seen, routes, official = set(), set(), Counter()
    checked = 0
    for split in SPLITS:
        data = {layout: V5Dataset(split, ll_layout=layout) for layout in LL_LAYOUTS}
        pool, events = (json.loads((ROOT / k / f"{split}.json").read_text(encoding="utf-8"))
                        for k in ("pool", "events"))
        faults = {e["case_id"]: e["faults"][0] for e in events if e["mode"] == "restart"}
        early = recovered = 0
        for row in pool:
            cid, recipes = row["case_id"], row["recipes"]
            f = faults[cid]
            signature = tuple(sorted((tuple(sorted(r["stage1_pm"])), tuple(sorted(r["stage2_pm"])),
                                      r["stage1_time"], r["stage2_time"], row["recipe_counts"][k])
                                     for k, r in recipes.items()))
            key = signature, tuple(row["ll_s"]), tuple(row["tbs_s"])
            if key in seen:
                raise ValueError(f"{cid} 重复生产内容")
            seen.add(key)
            routes.update(x[:2] for x in signature)
            if f["pm"] > 4:
                # 最早可进目标 PM 的物理下界。只计首片路径，忽略等待与竞争。
                first = min(r["stage1_time"] for r in recipes.values() if f["pm"] in r["stage2_pm"])
                earliest = 15 + row["ll_s"][0] + 3 * 20 + first + row["tbs_s"][0]
                early += f["start_s"] < earliest
                recovered += f["end_s"] < earliest
            for layout, dataset in data.items():
                for mode in MODES:
                    env = dataset.make_env(cid, mode)
                    verify(env, row, f, mode, layout)
                    checked += 1
                    if row["variant"] == "base" and layout == "pressure" and mode == "normal":
                        for name, (reference, _) in CASES.items():
                            if sorted(env.recipes.values()) == sorted(reference.values()):
                                official[name] += 1
        print(split, "cases", len(pool), "events", len(events), "early_stage2", early,
              "already_recovered", recovered, "fault_PMs", sorted({f["pm"] for f in faults.values()}),
              "windows_with_pm", len({tuple(f.values()) for f in faults.values()}), flush=True)
    print("distinct_tasks", len(seen), "routes", len(routes), "base_examples", dict(official))
    print("PASS DES idle checks", checked)


if __name__ == "__main__":
    main()
