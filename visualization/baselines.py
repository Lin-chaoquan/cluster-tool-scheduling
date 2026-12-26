"""工作台可直接运行的两种基线，均只在当前条件掩码内选择。"""

from rl_adapter.schema import PM_IDS
from .policy import _available_pms, _collect, _deliver, _efem


def _time(obs, recipe, pm):
    # P 在两组工时之间插入了第一道工序的四个兼容位。
    column = PM_IDS.index(pm)
    return obs["P"][recipe][column if column < 4 else column + 4]


def _dispatch(obs, actor, rows, mask, *, shortest):
    legal = [row for row, ok in zip(rows, mask, strict=True) if ok]
    if actor == "EFEM":
        # 不改变退片和重投的优先级。再由共用进片规则检查下游健康产能。
        if len(obs["W"]) >= (2 if shortest else 1):
            options = [r for r in legal if r["action_type"] == "EXIT"]
        elif shortest:
            def first_stage(row):
                if row["action_type"] != "LOAD":
                    return 0
                recipe = row["recipe_row"]
                pms = _available_pms(obs, recipe, False)
                return min((_time(obs, recipe, pm) for pm in pms), default=float("inf"))

            options = sorted(legal, key=first_stage)
        else:
            options = legal
        action = _efem(obs, options)
    elif obs["resources"][actor][4]:
        # 仅在持片时比较当前工序可立即接片的腔。ROTATE 只对准，后续另发 PLACE。
        chambers = [r for r in legal if r["destination"] in PM_IDS
                    and obs["resources"][r["destination"]][0]
                    and obs["resources"][r["destination"]][6]]
        if shortest and chambers:
            action = min(chambers, key=lambda r: _time(obs, r["recipe_row"], r["destination"]))
        else:
            action = chambers[0] if chambers else _deliver(obs, legal)
    else:
        action = _collect(obs, actor, legal)
    if action is None:
        action = next((r for r in legal if r["action_type"] == "WAIT"), legal[0])
    return action["candidate_id"]


def fifo(obs, actor, rows, mask, prefix):
    """单片串行。同配方按环境队列进片，跨配方和兼容空腔并列时取候选首项。"""
    return _dispatch(obs, actor, rows, mask, shortest=False)


def spt(obs, actor, rows, mask, prefix):
    """最多两片并行。初投比较首道最短工时，持片比较当前工序工时，同分按候选顺序。"""
    return _dispatch(obs, actor, rows, mask, shortest=True)
