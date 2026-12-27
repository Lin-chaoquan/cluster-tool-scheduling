"""在仓库根目录生成任务一无故障增量场景。算法和样例见 docs/task1-extra-dataset.md。"""
import argparse
import csv
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random

from evaluation.scenario import make_env

SEED = 20261227
V5 = Path("data/dataset/v5")
V53 = Path("data/dataset/v53_local")
STAGES = (range(4), range(4, 9))
SIZES = {"train": 4096, "validation": 128, "stress": 128}


def signature(recipes, counts):
    """工序内统一重排 PM 列，保留多配方是否共享同一腔，再消除配方命名影响。"""
    def ordered(names):
        quantities = tuple(counts[k] for k in names)
        stages = tuple(tuple(sorted(tuple(recipes[k][j] for k in names)
                                    for j in span)) for span in STAGES)
        return quantities, stages
    return min(ordered(names) for names in permutations(recipes))


def device_file(capacity):
    return V53 / "config" / f"device_{capacity}_10_10_50_2_restart.json"


def checked_json(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"本地文件与原清单不一致，请核对 {path}")
    return json.loads(content.decode("utf-8-sig"))


def legacy():
    """旧数据仅用于排重。检查使用到的文件，不加载故障表。"""
    v5_sums = json.loads((V5 / "manifest.json").read_text(encoding="utf-8-sig"))["sha256"]
    lines = (V53 / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    v53_sums = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    for capacity in (25, 50):
        cfg = device_file(capacity)
        checked_json(cfg, v53_sums.get(cfg.relative_to(V53).as_posix()))
    for split, n5, n53 in [("train", 1122, 2488), ("validation", 240, 500), ("test", 234, 556)]:
        name = f"pool/{split}.json"
        v5 = checked_json(V5 / name, v5_sums.get(name))
        files = sorted((V53 / split).glob("*_normal.json"))
        if (len(v5), len(files)) != (n5, n53):
            raise ValueError(f"{split} 需要 v5 的 {n5} 条和 V5.3 的 {n53} 条无故障生产记录，"
                             f"实际读取 {len(v5)} 和 {len(files)} 条")
        for d in v5:
            recipes = {k: [r["stage1_time"] if j in r["stage1_pm"] else
                           r["stage2_time"] if j in r["stage2_pm"] else 0
                           for j in range(1, 10)] for k, r in d["recipes"].items()}
            yield recipes, d["recipe_counts"]
        for path in files:
            d = checked_json(path, v53_sums.get(path.relative_to(V53).as_posix()))
            yield {k: r["pm_times_s"] for k, r in d["recipes"].items()}, d["recipe_counts"]


def vary(times, span, rng, strong):
    """只改一道工序的正工时，保留兼容关系和 0 值。"""
    ports = [i for i in span if times[i]]
    rng.shuffle(ports)
    base = times[ports[0]]
    if strong:
        factors = [rng.randint(124, 140), rng.randint(88, 95)] + [rng.randint(102, 114) for _ in ports[2:]]
        if rng.randrange(2):
            factors = [200 - f for f in factors]
    else:
        factors = [rng.randint(85, 97), rng.randint(103, 115)] + [rng.randint(85, 115) for _ in ports[2:]]
    for port, factor in zip(ports, factors):
        times[port] = round(base * factor / 100)


def group(rng, split, i):
    """按来源序号分层，依次产出标签、配方、片数。抽样顺序影响冻结的文件摘要。"""
    training = split == "train"
    n = rng.randrange(30, 51, 2) if training and i % 2 else rng.randint(15, 25)
    if (i // 2) % 4 == 0:
        counts = {"A": n}
    else:
        a = rng.choice([1, 2, n - 1, n - 2]) if rng.random() < 0.25 else rng.randint(3, n - 3)
        counts = {"A": a, "B": n - a}
    recipes = {}
    unequal = training and (i // 8) % 2
    for k in counts:
        times = recipes[k] = [0] * 9
        for span, bounds in zip(STAGES, [(50, 225), (90, 325)]):
            base = rng.randint(*bounds)
            for j in rng.sample(span, rng.randint(2, len(span))):
                times[j] = base
            if unequal:
                vary(times, span, rng, False)
    yield ("vary" if unequal else "control"), recipes, counts
    if training:
        return

    # 三种变体分别从同一对照生成，避免把工时变化带入单腔实验。
    lo = 27 if split == "validation" else 39
    length = lo + 2 * (i % 6)
    a = round(counts["A"] * length / n)
    yield "length", recipes, ({"A": a, "B": length - a} if len(counts) == 2 else {"A": length})
    key, span = rng.choice(list(counts)), STAGES[i % 2]
    timing = {k: v.copy() for k, v in recipes.items()}
    vary(timing[key], span, rng, True)
    yield "timing", timing, counts
    bottleneck = {k: v.copy() for k, v in recipes.items()}
    keep = rng.choice([j for j in span if recipes[key][j]])
    for j in span:
        if j != keep:
            bottleneck[key][j] = 0
    yield "bottleneck", bottleneck, counts


def export(root, split, source, tag, recipes, counts):
    """输出单个版本 1 文件，用独立环境核对库存和两项 PM 约束。"""
    wafers = [k for k, n in counts.items() for _ in range(n)]
    case = dict(version=1, recipes=recipes, faults=[],
                batch={f"W{i:02}": [k, 0] for i, k in enumerate(wafers, 1)})
    cfg = device_file(25 if len(wafers) <= 25 else 50)
    path = root / split / f"{source}_{tag}.json"
    with path.open("xb") as f:
        f.write((json.dumps(case, separators=(",", ":")) + "\n").encode())
    env = make_env(path, config=cfg, check_invariants=True)
    pm = env.get_rules()["PM"]
    if env.get_metrics()["total"] != len(wafers) or (pm["clean_s"], pm["residence_limit_s"]) != (50, 30):
        raise ValueError(f"库存或 PM 约束异常，请核对 {path} 和 {cfg}")
    return dict(split=split, source_id=source, tag=tag, total_wafers=len(wafers),
                A=counts["A"], B=counts.get("B", 0), path=path.relative_to(root).as_posix(),
                config=cfg.as_posix(), sha256=sha256(path.read_bytes()).hexdigest())


def build(root):
    """只写入新目录。旧数据缺失时在创建输出前停止。"""
    if root.exists():
        raise FileExistsError(f"{root} 已存在，请用 --out 指定新目录")
    rng = random.Random(SEED)
    try:
        old = list(legacy())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"缺少本地数据 {exc.filename}。请在仓库根目录准备 v5 和 V5.3，"
                                "见 docs/task1-extra-dataset.md") from exc
    seen = {signature(r, c) for r, c in old}
    templates = {signature(r, dict.fromkeys(r, 1)) for r, _ in old}
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for split, size in SIZES.items():
        (root / split).mkdir()
        for i in range(size):
            for _ in range(100):
                cases = list(group(rng, split, i))
                keys = {signature(r, c) for _, r, c in cases}
                forms = {signature(r, dict.fromkeys(r, 1)) for _, r, _ in cases}
                # 同组的 control 与 length 有意共享工时模板。
                if len(keys) == len(cases) and keys.isdisjoint(seen) and forms.isdisjoint(templates):
                    break
            else:
                raise RuntimeError(f"{split}_{i:04} 连续 100 次未能生成独立来源")
            seen.update(keys)
            templates.update(forms)
            for tag, r, c in cases:
                rows.append(export(root, split, f"{split}_{i:04}", tag, r, c))
        print(split, size, "sources validated", flush=True)
    with (root / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (root / "README.md").open("x", encoding="utf-8", newline="") as f:
        f.write(f"""# 任务一无故障增量场景

固定种子 {SEED}。已加载核对 {len(rows)} 份版本 1 场景，按含片数和忽略片数的工时矩阵与 {len(old)} 条旧记录排重。未调度至完工，包内不含专家动作。见仓库 docs/task1-extra-dataset.md。

train 供训练。validation 和 stress 按 source_id 比较 control、length、timing、bottleneck，压力组仅在冻结模型后使用。长批使用单个容量 50 的虚拟 FOUP。清洁 50 秒，驻留上限 30 秒。

在仓库根目录运行 `uv run --locked python -m scenarios.generate_extra --out outputs/v53_study/extra`。若目录已有内容，请把 --out 改为未存在的目录，例如 outputs/task1_extra。manifest.csv 中 path 相对本目录，config 相对仓库根目录。
""")
    print(len(rows), "cases checked against", len(old), "legacy cases")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="尚未存在的新目录，如 outputs/v53_study/extra")
    args = parser.parse_args(argv)
    try:
        build(args.out)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
