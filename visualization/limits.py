"""工作台的无故障物理下界。只用初始工艺和设备参数，不参与在线决策。"""
from collections import Counter
from heapq import merge
from itertools import count, islice
from math import isfinite

from simulator.topology import ToolTopology


# 经原生环境定时发令、全批良品和清洁完成验证。仅存工期，不存动作。
# 键为逐腔工时和片数，限标准设备、单配方、TBS 50/2 秒。
_VERIFIED = {
    (200,) * 4 + (300,) * 5: {25: 2880, 50: 5130},
    (180,) * 4 + (330,) * 3 + (0, 0): {25: 3822, 50: 7012},
}


def _standard(devices):
    """仅接受推导及实测所用的连接、初态和机械时序。TBS 另按实际秒数计算。"""
    topology = ToolTopology.from_config(devices)
    ll, pm, tbs = devices["LL"], devices["PM"], devices["TBS"]
    efem, tm = devices["EFEM"], devices["TM"]
    rotation = tm["empty_rotation"]
    return (
        topology.load_port_id == "LL-A" and ll["mode"] == "dedicated"
        and ll["initial"] == {"LL-A": "ATM", "LL-B": "ATM"}
        and ll["switch_s"] in (10, {"pump_down": 10, "vent": 10}, {"LL-A": 10, "LL-B": 10})
        and ll.get("capacity", 2) == 2 and pm.get("capacity", 1) == 1
        and pm["clean_s"] == 50 and pm["residence_limit_s"] == 30
        and topology.inbound_slots == ("TBS-A.IN", "TBS-B.IN")
        and tbs.get("capacity_per_slot", 1) == 1
        and devices["FOUP"]["initial"]["start_time"] == efem["initial"]["start_time"] == 0
        and efem["timing_s"] == dict(load_time=15, transport_time=12, placement_time=3, unload_time=5)
        and (tm["pick_s"], tm["rotate_s"], tm["place_s"]) == (5, 10, 5)
        and rotation["allow_preposition"] is True and rotation["reserve_target"] is False
        and rotation["duration_s"] == 10
        and rotation["initial_facing"] == {"TMA": "LL-A", "TMB": "TBS-A.IN"}
    )


def _finishes(times):
    """忽略机械臂冲突，从同一时刻起算各兼容腔第 1、2、… 片的加工结束时刻。"""
    def chamber(p):
        return (p + i * (p + 60) for i in count())

    return merge(*(chamber(p) for p in times if p))


def _stage_bound(times, n):
    """每台腔相邻开工至少相隔加工 p、取 5、清洁 50、放 5，共 p+60 秒。

    等工时 m 腔时，令 k=ceil(n/m)。当 n−m(k−1)≥2 时，至少有一腔做 k+1
    片或两腔各做 k 片。前者多花的 p+60 至少为 70。后者记这两腔第 i 次
    开工中较早、较晚者为 x_i、y_i。第一次间隔至少 30 秒。若较晚的腔下一轮
    先开工，y_{i+1}≥y_i+p+90。否则看该腔取片和 x_{i+1} 的先后。若先取，
    取转放 20、空转 10、再取转放 20，之后还需 30 秒，故 y_{i+1}≥y_i+p+80。
    若后取，换向、取片、清洁、放片使 y_{i+1}≥x_{i+1}+70≥x_i+p+130。
    结合 x_i≥(i−1)(p+60)，第 k 次额外延迟至少 min(70,30+20(k−1)) 秒。
    """
    n_th = next(islice(_finishes(times), n - 1, None))
    active = [p for p in times if p]
    m = len(active)
    # 假定无腔超过 k 片。前 k−1 轮后剩余至少两片才可用双腔加强。
    if m >= 2 and len(set(active)) == 1 and n % m != 1:
        n_th += min(70, 30 + 20 * ((n - 1) // m))
    return n_th


def _arm_bound(n, first, second, rows, buf_in, buf_out):
    """TMA 每片三次搬运，取片开始相隔至少 30 秒（同腔也须加工至少 10 秒）。

    第 k 次首道出腔与第一次 OUT 取片两者中较早的一次，之前至多有 k−1 次
    首道出腔、m1+k−1 次入腔。TMB 最后一次从 IN 取片时，最多有 m2−1 片
    还在末道 PM（否则持片后无法放片）、两片在 OUT 和这最后一片。此前 TMA
    至少已做完 2n 次首道搬运和 n−m2−2 次 OUT 取片。再加末片的最短余程。
    """
    m1, m2 = sum(bool(p) for p in first), sum(bool(p) for p in second)
    j = 2 * n + max(0, n - m2 - 2)
    first_out = 105 + buf_in + buf_out + min(
        min(filter(None, row[:4])) + min(filter(None, row[4:])) for row in rows)
    tail = 20 + min(filter(None, second)) + 55 + buf_out
    lower = 25 + 30 * (3 * n - 1) + 20 + 15
    for k, end in enumerate(islice(_finishes(first), n), 1):
        position = m1 + 2 * k - 1
        if position > j:
            break
        start = min(45 + end, first_out)
        lower = max(lower, start + 30 * (j - position) + 5 + tail)
    return lower


def _calculate(rows, buf_in, buf_out, single_recipe):
    """分别约束单配方需求和整批需求。整批放松为每个 PM 可用的最短工时。"""
    n = rows.total()
    best = tuple(min(filter(None, column), default=0) for column in zip(*rows))
    arm = _arm_bound(n, best[:4], best[4:], rows, buf_in, buf_out)
    pm = [0, 0]
    # 每个方向有两个独立槽，单槽的交接和缓冲至少占用 5+缓冲+5 秒。
    steady = min(3600 / 90, 7200 / (buf_in + 10), 7200 / (buf_out + 10))
    groups = list(rows.items())
    if len(rows) > 1:
        groups.append((best, n))
    for row, size in groups:
        for stage, (times, other) in enumerate(((row[:4], row[4:]), (row[4:], row[:4]))):
            # 进退片、切压及五次搬运至少用 140 秒，另计缓冲和另一道工序。
            earliest = 140 + buf_in + buf_out + min(filter(None, other))
            pm[stage] = max(pm[stage], earliest + _stage_bound(times, size))
            rate = sum(3600 / (p + 60) for p in times if p)
            steady = min(steady, rate * n / size)
    lower = max(arm, *pm)
    feasible = None
    if single_recipe and (buf_in, buf_out) == (50, 2):
        feasible = _VERIFIED.get(best, {}).get(n)
    bottleneck = ("TMA 搬运", "首道 PM", "末道 PM")[[arm, *pm].index(lower)]
    return dict(available=True, lower_s=lower, arm_s=arm, pm_s=max(pm), pm_stages_s=pm,
                steady_wph=steady, batch_wph=3600 * n / lower,
                feasible_s=feasible, optimal=feasible == lower, bottleneck=bottleneck)


def estimate_limits(recipes, batch, devices) -> dict:
    """估算全良品、零时释放、无故障的任务一标准设备上限，单位秒和片/小时。

    LL 10/10、TM 5/10/5、空转 10、清洁 50、驻留 30，正加工时间至少 10 秒。
    工期下界取 TMA 与两道 PM 下界的最大值。批次产能上界为 3600N/工期下界。
    稳态保持本批配比，取 40 片/小时、TBS 和各 PM 组容量上界的最小值。
    feasible_s 仅表示已实测的定时排程工期，与下界相等才证明最优。
    """
    try:
        if not _standard(devices):
            return dict(available=False, reason="仅支持标准设备连接、切压、机械工时和清洁规则")
        slots = devices["TBS"]["slots_s"]
        if any(type(t) not in (int, float) or not isfinite(t) or t <= 0 for t in slots.values()):
            return dict(available=False, reason="缓冲时间须为正的有限秒数")
        if not batch or len(batch) > devices["FOUP"]["initial"]["capacity"]:
            return dict(available=False, reason="批次为空或超过 FOUP 容量")
        amounts = Counter()
        for name, release in batch.values():
            if type(release) not in (int, float) or release != 0:
                return dict(available=False, reason="仅适用于全部晶圆在 0 秒释放的批次")
            amounts[name] += 1
        rows = Counter()
        for name, size in amounts.items():
            row = tuple(recipes[name])
            if len(row) != 9 or not any(row[:4]) or not any(row[4:]) or any(
                    type(p) not in (int, float) or not isfinite(p) or p != 0 and p < 10 for p in row):
                return dict(available=False, reason="每道工序须有兼容腔，正加工工时须至少 10 秒")
            rows[row] += size
        result = _calculate(rows, slots["IN"], slots["OUT"], len(amounts) == 1)
        if not isfinite(result["lower_s"]):
            return dict(available=False, reason="工时超过可估算范围")
        return result
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return dict(available=False, reason="设备、批次或配方参数不完整或格式不匹配")
