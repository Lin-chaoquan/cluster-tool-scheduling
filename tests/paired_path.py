"""四组官方示例的双槽固定验收轨迹。只读题面工时，所有发令时刻均预先确定。"""
from itertools import pairwise

from tests.test_batch_validation import CASES, fixed_steps


def _chamber(times, stage, offset):
    """同类腔工时相同，轮换覆盖该配方的每个兼容腔。"""
    indices = range(4) if stage == 1 else range(4, 9)
    allowed = [i for i in indices if times[i] > 0]
    index = allowed[offset % len(allowed)]
    return f"PM{index + 1}", times[index]


def _pair_steps(recipes, pair_index):
    """每组两片同时在制，时间相对本组首片发令时刻。"""
    commands = {}

    def issue(at, actor, action, target=None):
        group = commands.setdefault(at, {})
        if actor in group:
            raise ValueError(f"{at} 秒重复安排 {actor}")
        group[actor] = (action, target)

    def move(at, actor, source, target):
        # 机械臂已对准来源。按 5、10、5 秒分别发令。
        issue(at, actor, "PICK", source)
        issue(at + 5, actor, "ROTATE", target)
        issue(at + 15, actor, "PLACE", target)

    first, second = "A", "B" if "B" in recipes else "A"
    pm_a1, t_a1 = _chamber(recipes[first], 1, pair_index)
    pm_b1, t_b1 = _chamber(recipes[second], 1, pair_index + 1)
    pm_a2, t_a2 = _chamber(recipes[first], 2, pair_index)
    pm_b2, t_b2 = _chamber(recipes[second], 2, pair_index + 1)

    # 两次进片共 30 秒，满腔抽真空 10 秒。前一组结束后两臂均需空手换向。
    issue(0, "EFEM", "LOAD", first)
    if pair_index:
        issue(0, "TMA", "ROTATE", "LL-A")
        issue(0, "TMB", "ROTATE", "TBS-A.IN")
    issue(15, "EFEM", "LOAD", second)
    move(40, "TMA", "LL-A", pm_a1)
    issue(60, "TMA", "ROTATE", "LL-A")
    move(80, "TMA", "LL-A", pm_b1)
    issue(100, "TMA", "ROTATE", pm_a1)

    # 首道分别在 60、100 秒开工。两片出腔时刻相隔至少 30 秒。
    end_a1, end_b1 = 60 + t_a1, 100 + t_b1
    move(end_a1, "TMA", pm_a1, "TBS-A.IN")
    issue(end_a1 + 20, "TMA", "ROTATE", pm_b1)
    move(end_b1, "TMA", pm_b1, "TBS-B.IN")

    # 搬运 20 秒、进片缓冲 50 秒。混 Run 3 的首片额外等 60 秒，
    # 将两次进片间隔控制在 80 秒内，以便两片的第二道加工也重叠。
    pick_b = end_b1 + 70
    pick_a = max(end_a1 + 70, pick_b - 80)
    move(pick_a, "TMB", "TBS-A.IN", pm_a2)
    issue(pick_a + 20, "TMB", "ROTATE", "TBS-B.IN")
    move(pick_b, "TMB", "TBS-B.IN", pm_b2)

    # 混 Run 1、2 后进先出。TMB 对准先完工的腔，TMA 预先对准其退片缓冲槽。
    early, late = sorted([
        (pick_a + 20 + t_a2, pm_a2, "TBS-A.OUT"),
        (pick_b + 20 + t_b2, pm_b2, "TBS-B.OUT"),
    ])
    if early[1] != pm_b2:
        issue(pick_b + 20, "TMB", "ROTATE", early[1])
    issue(end_b1 + 20, "TMA", "ROTATE", early[2])
    for end, chamber, slot in (early, late):
        move(end, "TMB", chamber, slot)
        move(end + 22, "TMA", slot, "LL-B")
    issue(early[0] + 20, "TMB", "ROTATE", late[1])
    issue(early[0] + 42, "TMA", "ROTATE", late[2])

    # 末片加工完成后，搬运 20 + 缓冲 2 + 搬运 20 + 回气 10 + 两次退片 10。
    issue(late[0] + 52, "EFEM", "EXIT")
    issue(late[0] + 57, "EFEM", "EXIT")
    for start, until in pairwise([*sorted(commands), late[0] + 62]):
        yield until, commands[start]


def paired_steps(case: str):
    """给 env.step 提供 (绝对截止秒数, 联合指令)，12 组双片后单独运行第 25 片。"""
    recipes, _ = CASES[case]
    now = 0
    for pair_index in range(12):
        start = now
        for until, commands in _pair_steps(recipes, pair_index):
            now = start + until
            yield now, commands
    for duration, commands in fixed_steps("A", recipes["A"], first=False, last=True):
        now += duration
        yield now, commands
