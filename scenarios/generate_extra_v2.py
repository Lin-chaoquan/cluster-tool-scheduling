"""保留原无故障增量包，另抽 128 个测试来源，生成独立的四划分版本。"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random

from scenarios import generate_extra as base

DEFAULT_SOURCE = Path("outputs/v53_study/extra")
DEFAULT_OUT = Path("outputs/task1_extra_v2")
SOURCE_SHA = "023f3540a9c153e72a59117eb7be39a53e76ca45defb23795d500e942a804ca8"
SEED = 20261228
SOURCES = 128
SPLITS = ("train", "validation", "test", "stress")


def originals(source):
    """校验冻结清单与场景原件，之后原样复制已校验的字节。"""
    manifest = (source / "manifest.csv").read_bytes()
    if sha256(manifest).hexdigest() != SOURCE_SHA:
        raise ValueError("需要首版 5120 个无故障增量场景的原始清单")
    for row in csv.DictReader(StringIO(manifest.decode("utf-8-sig"))):
        content = (source / row["path"]).read_bytes()
        if sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"首版场景摘要不符 {row['path']}")
        yield row, content


def new_groups(excluded):
    """沿用首版生成与排重方法。测试每两个来源分别抽一次较短和较长的奇数批。"""
    rng = random.Random(SEED)
    exact, templates = set(), set()
    for recipes, counts in excluded:
        exact.add(base.signature(recipes, counts))
        templates.add(base.signature(recipes, dict.fromkeys(recipes, 1)))
    for i in range(SOURCES):
        # 只复用抽样规则，不读取验证或压力场景作为四联组的对照。
        band = "validation" if i % 2 == 0 else "stress"
        for _ in range(100):
            cases = list(base.group(rng, band, i // 2))
            keys = {base.signature(r, c) for _, r, c in cases}
            forms = {base.signature(r, dict.fromkeys(r, 1)) for _, r, _ in cases}
            if len(keys) == 4 and len(forms) == 3 and keys.isdisjoint(exact) and forms.isdisjoint(templates):
                break
        else:
            raise RuntimeError(f"test_{i:04} 连续 100 次未能生成独立来源")
        exact.update(keys)
        templates.update(forms)
        yield f"test_{i:04}", cases


def build(source, out):
    """仅创建新目录。已有三划分不重新抽样，不修改原件或配置。"""
    if out.exists():
        raise FileExistsError(f"{out} 已存在，请用 --out 指定新目录")
    frozen = list(originals(source))
    excluded = list(base.legacy())
    for _, content in frozen:
        d = json.loads(content)
        counts = Counter(name for name, _ in d["batch"].values())
        excluded.append((d["recipes"], counts))
    groups = list(new_groups(excluded))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for split in SPLITS:
        (out / split).mkdir()
        if split == "test":
            for key, cases in groups:
                for tag, recipes, counts in cases:
                    rows.append(base.export(out, split, key, tag, recipes, counts))
        else:
            for row, content in frozen:
                if row["split"] == split:
                    with (out / row["path"]).open("xb") as f:
                        f.write(content)
                    rows.append(row)
        subset = [r for r in rows if r["split"] == split]
        print(split, len(subset), "cases", sum(int(r["total_wafers"]) for r in subset), "wafers", flush=True)
    manifest = out / "manifest.csv"
    with manifest.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    digest = sha256(manifest.read_bytes()).hexdigest()
    with (out / "README.md").open("x", encoding="utf-8", newline="") as f:
        f.write(f"""# 任务一无故障增量包 V2

保留首版 4,096 个训练场景、512 个验证场景和 512 个压力场景的原始字节及清单行。独立新增 128 个测试来源，每个来源 4 个场景，共 5,632 份版本 1 输入。只用 train 训练，用 validation 选型。冻结模型后分别报告 test 和 stress，避免跨划分调参。

新测试种子为 {SEED}。每次重新抽取 control，沿用 scenarios/generate_extra.py 的两道配方、片数和逐腔扰动规则。length 交替取 27–37、39–49 的奇数片数，按原配比取整。timing 只变一个配方的一道工时，bottleneck 将该道限制为一台兼容腔。三项各自与同源 control 配对。按工序统一重排腔号、交换配方名，并用含片数及忽略片数两套签名与 v5、V5.3、原三划分及已生成的新来源排重。

清单 path 相对本目录，config 相对仓库根目录，sha256 是 JSON 字节摘要。每批零秒释放，无预设故障，清洁 50 秒，驻留上限 30 秒。长批用单个容量 50 的虚拟 FOUP，属于工程扩展。新测试场景经 make_env 初始化核对库存，未验证整批完成。本包不含专家动作。

仓库根目录放好 v5、V5.3 与首版增量包后，执行 `uv run --locked python -m scenarios.generate_extra_v2 --source outputs/v53_study/extra --out outputs/task1_extra_v2`。已存在时请用新的输出目录。

清单 SHA-256 为 `{digest}`。
""")
    print("manifest SHA-256", digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="首版无故障增量包")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="尚未存在的新目录")
    args = parser.parse_args(argv)
    try:
        build(args.source, args.out)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(f"请核对首版无故障包、v5 和 V5.3 本地数据及输出目录。{exc}")


if __name__ == "__main__":
    main()
