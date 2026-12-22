"""三个执行器使用同一时刻的候选集合，未指定的执行器默认等待。"""
HEADS = ("EFEM", "TMA", "TMB")


def validate(actions, candidates):
    for head, action in actions.items():
        if head not in candidates or action not in candidates[head]:
            raise ValueError(f"非法动作 {head} {action}")
    # 当前拓扑内，两个 TM 对同向缓冲槽只能一取一放。
    # 空槽只能放，非空槽只能取；EFEM 与 TMA 气压条件互斥。
    return [(h, *actions[h]) for h in HEADS if h in actions and actions[h][0] != "WAIT"]
