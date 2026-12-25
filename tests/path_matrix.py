"""题面四组配方的单片固定轨迹，覆盖每对兼容 PM 与两站进退片槽的组合。"""
from itertools import product

from tests.test_batch_validation import CASES, fixed_steps


def iter_paths(case: str):
    """按配方、首道 PM、进片槽、末道 PM、退片槽的顺序枚举路径。"""
    recipes, _ = CASES[case]
    for recipe_letter, times in recipes.items():
        first = [f"PM{i}" for i in range(1, 5) if times[i - 1] > 0]
        second = [f"PM{i}" for i in range(5, 10) if times[i - 1] > 0]
        for path in product(first, ("TBS-A.IN", "TBS-B.IN"), second, ("TBS-A.OUT", "TBS-B.OUT")):
            yield (recipe_letter, *path)


def path_steps(case: str, recipe_letter: str, pm_a: str, inbound: str, pm_b: str, outbound: str):
    """生成单片发令及绝对截止秒数。两次可能的空转都与其他设备动作重叠。"""
    now = 0
    for delay, commands in fixed_steps(recipe_letter, CASES[case][0][recipe_letter], first=True,
                                       last=True, route=(pm_a, inbound, pm_b, outbound)):
        now += delay
        yield now, commands
