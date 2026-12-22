"""任务一单片交接验收。指定路线用于核对时序，不承担调度优化。"""
import json
from environment import ClusterToolEnv


def verify_path(env, recipe, pm_a, pm_b):
    commands = [("EFEM","LOAD",recipe)]
    for head, src, dst in [
        ("TMA","LL-A",pm_a), ("TMA",pm_a,"TBS-A.IN"),
        ("TMB","TBS-A.IN",pm_b), ("TMB",pm_b,"TBS-B.OUT"),
        ("TMA","TBS-B.OUT","LL-B")]:
        commands.extend([(head,"PICK",src),(head,"ROTATE",dst),(head,"PLACE",dst)])
    commands.append(("EFEM","EXIT",None))
    for head, action, target in commands:
        while (action, target) not in env.get_actions()[head]:
            _,_,done,blocked,_ = env.step({})
            if done or blocked:
                raise RuntimeError((head, action, target))
        env.step({head:(action,target)})
    while not env.machine.foup.all_successful:
        if env.step({})[3]:
            raise RuntimeError("退片受阻")
    return env.get_metrics()


if __name__ == "__main__":
    demo = ClusterToolEnv(batch={"W01":("single",0)})
    print(json.dumps(verify_path(demo,"single","PM2","PM6"), indent=2))
