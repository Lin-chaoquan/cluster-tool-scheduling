"""V2 加工续作的离线工期下界。仅评估全批良品，不向策略提供停机表。"""

from collections import Counter
from itertools import product

from evaluation.audit_v2_wph import intact_finishes
from visualization.limits import _stage_bound, estimate_limits


def _work_end(start, work, machines, windows):
    """分段累计健康腔秒数。允许分数秒，不能把下界向上取整。"""
    now = start
    for boundary in sorted({t for window in windows for t in window if t > start}):
        healthy = machines - sum(a <= now < b for a, b in windows)
        available = healthy * (boundary - now)
        if work <= available:
            return now + work / healthy
        work -= available
        now = boundary
    return now + work / machines


def _group_bound(row, size, outages, hits):
    """一个配方或全批的必要时间。hits 是本组加工被打断的 PM 下标。"""
    first = min(filter(None, row[:4]))
    second = min(filter(None, row[4:]))
    lower = 0
    # 工序开工、完工余程、从中断退片到同工序重投开工的最短秒数。
    for ids, start, tail, trip, p in (
        (range(4), 45, 147 + second, 80, first),
        (range(4, 9), 135 + first, 57, 172, second),
    ):
        active = [k for k in ids if row[k]]
        interrupted = hits.intersection(active)
        q = len(interrupted)
        # 同一片可能二次中断。最多 q 片拆分，至少 size-q 片在同腔完整加工。
        intact = size - q
        end = start + p
        if intact > 0:
            finishes = intact_finishes(row, intact, active, start, outages)
            # 只对完整加工的子集应用普通 PM 排程下界。
            end = max(end, finishes[intact - 1], start + _stage_bound([row[k] for k in active], intact))
        if q:
            windows = [outages[k] for k in active if k in outages]
            # 续作换腔保留剩余秒数。每片总加工至少 p，每次中断多一次进腔。
            # 每腔最后一次可不计周转。取片可能与停机重叠，按每段最多 5 秒扣除。
            gaps = max(0, size + q - len(active))
            work = size * p + 60 * gaps - 5 * min(gaps, len(windows))
            end = max(end, _work_end(start, work, len(active), windows))
            for k in interrupted:
                a, b = outages[k]
                # 到 a 最多已加工 a-start 秒。单腔还须等修复、清洁和放片。
                retry = max(a + trip, b + 55) if len(active) == 1 else a + trip
                end = max(end, retry + max(0, start + p - a))
        lower = max(lower, end + tail)
    return lower


def _arm_bound(n, best, recipes, outages, hits):
    """TMA 搬运总量及所有片首次进入末道区域所需的时间。"""
    m1 = sum(bool(t) for t in best[:4])
    m2 = sum(bool(t) for t in best[4:])
    first_hits = [k for k in hits if k < 4]
    q = len(first_hits)
    # 每次中断多两趟 TMA。仅首道的中断和续作可能短于 10 秒，
    # 每次中断至多两个短片段，分别允许少一次 10 秒的空转。
    discount = 20 * q
    lower = 25 + 30 * (3 * n + 2 * len(hits) - 1) + 20 + 15 - discount
    # 只计入首道的进出腔及 OUT 取片。忽略末道重投时的 LL-A 到 IN。
    j = 2 * (n + q) + max(0, n - m2 - 2)
    tail = 20 + min(filter(None, best[4:])) + 57
    first_out = 157 + min(
        min(filter(None, row[:4])) + min(filter(None, row[4:])) for row in recipes.values()
    )
    # 末道中断也可提前到达 OUT。首道的强退不经过 OUT。
    for k in hits:
        if k >= 4:
            first_out = min(first_out, outages[k][0] + 22)
    # 首道出腔包含完整加工、被中断、拆分后的最终完成三类。
    # 每个中断最多贡献一个额外完工。重复中断时保留多余候选，只会放松。
    ends = intact_finishes(best, n, range(4), 45, outages)
    for k in first_hits:
        a = outages[k][0]
        p = min(filter(None, recipes[hits[k]][:4]))
        ends.extend((a, max(a, 45 + p) + 80))
    for k, end in enumerate(sorted(ends)[: n + q], 1):
        # 第 k 次首道出腔与第一次 OUT 取片中较早者，前面至多有
        # m1+k-1 次入腔和 k-1 次出腔。第 j 次取片须在最后一片首入 IN
        # 被 TMB 取走之前完成。该片的末道即使中断也须做足总加工秒数。
        position = m1 + 2 * k - 1
        if position > j:
            break
        lower = max(lower, min(end, first_out) + 30 * (j - position) - discount + 5 + tail)
    return lower


def resume_limits(case, device):
    """V2 专用。不同停机命中情况之间取最小，同一情况内各必要时间取最大。"""
    pm = device["PM"]
    if pm["processing_fault"] != "resume" or pm["cleaning_fault"] != "resume":
        raise ValueError("仅支持加工与清洁均为 resume")
    if device["TBS"]["slots_s"] != {"IN": 50, "OUT": 2}:
        raise ValueError("仅支持 V2 标准缓冲时间")
    recipes, batch = case["recipes"], case["batch"]
    normal = estimate_limits(recipes, batch, device)
    if not normal["available"]:
        raise ValueError(normal["reason"])
    counts = Counter(name for name, _ in batch.values())
    if (
        set(recipes) != set(counts)
        or len(counts) > 2
        or any(type(t) is not int for name in counts for t in recipes[name])
    ):
        raise ValueError("V2 仅支持至多两种在用配方、整数秒工时")
    faults = case.get("faults", [])
    if len(faults) > 2:
        raise ValueError("仅支持至多两次停机")
    outages = {}
    choices = []
    for target, a, b in faults:
        if target not in {f"PM{i}" for i in range(1, 10)}:
            raise ValueError("未知 PM")
        k = int(target[2:]) - 1
        if k in outages or type(a) is not int or type(b) is not int or a < 0 or b - a < 15:
            raise ValueError("V2 停机须为不同 PM、非负整数秒且持续至少 15 秒")
        outages[k] = (a, b)
        choices.append([None] + [name for name in counts if recipes[name][k]])

    n = len(batch)
    best = tuple(min(filter(None, col), default=0) for col in zip(*(recipes[name] for name in counts)))
    branches = []
    for pattern in product(*choices):
        hits = {k: name for k, name in zip(outages, pattern) if name is not None}
        lower = _arm_bound(n, best, recipes, outages, hits) if hits else normal["lower_s"]
        for name, size in counts.items():
            subset = {k for k, owner in hits.items() if owner == name}
            lower = max(lower, _group_bound(recipes[name], size, outages, subset))
        if len(counts) > 1:
            lower = max(lower, _group_bound(best, n, outages, set(hits)))
        branches.append(lower)
    lower = min(branches)
    return dict(
        total_wafers=n,
        normal_lower_s=normal["lower_s"],
        normal_upper_wph=normal["batch_wph"],
        no_hit_lower_s=branches[0],
        hit_lower_s=min(branches[1:], default=None),
        fault_lower_s=lower,
        fault_upper_wph=3600 * n / lower,
    )
