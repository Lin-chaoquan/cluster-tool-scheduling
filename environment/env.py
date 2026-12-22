"""任务一公共入口，Gym 风格五元组，暂不依赖第三方包。"""
from pathlib import Path
from math import isfinite, inf
from copy import deepcopy
from simulator import Equipment
from simulator.faults import schedule
from .action import HEADS, validate

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "device_models.json"


class ClusterToolEnv:
    def __init__(self, *, recipes=None, batch=None, faults=(), config=CONFIG):
        self.config = config
        self.recipes, self.batch = deepcopy((recipes, batch))
        self.intervals = tuple(faults)
        self.reset()

    def reset(self, *, seed=0):
        self.seed = seed  # 设备层当前完全确定，种子仅记录
        self.machine = Equipment(self.config, self.recipes, self.batch)
        self._events = schedule(self.intervals, self.machine.pm)
        self._log = []
        self._external()
        return self.observe(), self._info()

    def observe(self):
        return self.machine.observe()

    def get_actions(self):
        return {h:self.machine.candidates(h) for h in HEADS}

    def _info(self):
        return dict(time=self.machine.now, candidates=self.get_actions(), seed=self.seed)

    def _record(self, kind, **details):
        self._log.append(dict(time=self.machine.now, event=kind, **details))

    def get_logs(self):
        return deepcopy(self._log)

    def set_fault(self, pm, failed=True):
        self.machine.fault(pm, failed)
        self._record("fault" if failed else "recovery", pm=pm)

    def _external(self):
        while self._events and self._events[0][0] == self.machine.now:
            _, pm, failed = self._events.pop(0)
            self.set_fault(pm, failed)

    def _cycle(self):
        m = self.machine
        for name, q in m.ll.items():
            if name in m.locks or not (q.is_atmospheric or q.is_vacuum):
                continue
            wants_vacuum = (q.active_wafer is not None) == (name == "LL-A")
            if wants_vacuum != q.is_vacuum:
                m.switch(name)
                self._record("switch", device=name)

    def step(self, actions):
        """接收 {执行器: (动作, 目标)}。一次推进到最近事件，空字典即等待。"""
        m = self.machine
        if m.foup.all_successful:
            raise RuntimeError("批次已完成，请 reset")
        start = m.now
        available = self.get_actions()
        commands = validate(actions, available)
        for head, action, target in commands:
            m.act(head, action, target)
            self._record(action, head=head, target=target)
        self._cycle()
        t = min(m.next_event(), self._events[0][0] if self._events else inf)
        if not isfinite(t):
            if any(a != "WAIT" for choices in available.values() for a,_ in choices):
                raise ValueError("当前可以执行动作，但没有后续事件可供等待")
            return self.observe(), 0.0, False, True, dict(self._info(), reason="blocked", dt=0)
        m.advance(t)
        self._external()
        self._cycle()
        self._record("boundary", returned=m.foup.finished_count)
        return self.observe(), 0.0, m.foup.all_successful, False, dict(self._info(), dt=t-start)

    def get_metrics(self):
        m = self.machine
        n = m.foup.finished_count
        return dict(elapsed_s=m.now, completed=n, total=m.foup.total_count,
                    completion_rate=n/m.foup.total_count,
                    makespan_s=m.now if m.foup.all_successful else None,
                    wph=3600*n/m.now if m.now else 0,
                    wlc_count=sum(s>0 for _,_,s in m.residence_log),
                    wlc_overtime_s=sum(s for _,_,s in m.residence_log))
