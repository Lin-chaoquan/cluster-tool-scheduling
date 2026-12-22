"""事件推进与设备交接。每个实例拥有独立设备及时间。"""
import json
from math import inf, isfinite
from pathlib import Path

from .device_models import FOUP, EFEM, EFEMState, LL, TM, PM, TBS, BufferSlot, Wafer, _require
from .constraints import CandidateRules


class Equipment(CandidateRules):
    """事件接口。load、exit、switch、act、fault 只在当前 now 发起。
    advance(t) 结算不晚于 t 的动作。策略应在每个有效事件后重新观测。
    """

    def __init__(self, path, recipes=None, batch=None):
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        self.now = 0
        self.recipes = {k: tuple(v) for k, v in
                        (c["example"]["recipes"] if recipes is None else recipes).items()}
        for v in self.recipes.values():
            _require(len(v) == 9 and all(isfinite(x) and x >= 0 for x in v)
                     and any(v[:4]) and any(v[4:]), "每类需要9项工时且两阶段均可加工")
        cfg = c["FOUP"]["initial"]
        if batch is None:
            batch = {k: ("single", 0) for k in cfg["wafer_ids"]}
        _require(bool(batch))
        ws = {k: Wafer(k, r, t) for k, (r, t) in batch.items()}
        _require(all(w.recipe in self.recipes and isfinite(w.release) and w.release >= 0
                     for w in ws.values()))
        self.foup = FOUP(cfg["device_id"], cfg["capacity"], ws)
        self.ll = {k: LL(k, v, c["LL"]["switch_s"]) for k,v in c["LL"]["initial"].items()}
        self.efem = EFEM.from_json(path, self.foup, self.ll["LL-A"], self.ll["LL-B"])
        self.tbs = {k: TBS(k, c["TBS"]["slots_s"]) for k in c["TBS"]["stations"]}
        slots = {s.device_id:s for station in self.tbs.values() for s in station.slots.values()}
        self.pm = {f"PM{i}": PM(f"PM{i}", c["PM"]) for i in range(1, 10)}
        self.ports = {**self.ll, **slots, **self.pm}
        self.tm = {k: TM(k, [*reach, *slots], c["TM"]) for k,reach in c["TM"]["reach"].items()}
        self.positions = ("FOUP", "EFEM", *self.tm, *self.ports)
        self.efem_due = inf
        self.locks = set()
        self.residence_log = []

    def switch(self, name):
        ll = self.ll[name]
        _require(name not in self.locks)
        ll.switch(self.now)

    def fault(self, pm, failed=True):
        self.pm[pm].set_fault(failed, self.now)

    def load(self, recipe):
        e, f = self.efem, self.foup
        q = self.ll["LL-A"]
        _require(e.load_allowed and not q.active_wafer and "LL-A" not in self.locks)
        w = next((w for w in f.wafers.values() if w.recipe == recipe
                  and w.release <= self.now and w.wid in f._waiting_wafer_ids), None)
        _require(w is not None, "无已释放的对应晶圆")
        f.start_pick(w.wid, self.now)
        f.finish_pick(w.wid, self.now)
        e.start_load(w.wid, self.now)
        w.location = "EFEM"
        self.locks.add("LL-A")
        self.efem_due = self.now+e.load_time
        return w

    def exit(self):
        q, e = self.ll["LL-B"], self.efem
        w = q.active_wafer
        _require(e.unload_allowed and w and w.stage == 2 and "LL-B" not in self.locks)
        self.foup.start_return(w.wid, self.now)
        e.start_unload(w.wid, self.now)
        q.active_wafer = None
        w.location, w.ready = "EFEM", None
        self.locks.add("LL-B")
        self.efem_due = self.now+e.unload_time

    def _end_efem(self):
        w = self.efem.finish(self.now)
        if w.stage == 0:
            w.location = "LL-A"
            self.ll["LL-A"].active_wafer = w
            self.locks.remove("LL-A")
        else:
            self.foup.finish_return(w.wid, self.now)
            w.location, w.returned = "FOUP", True
            self.locks.remove("LL-B")
        self.efem_due = inf

    def act(self, head, action, target=None):
        """输入为执行器 head、动作 action 和目标 target，启动动作并返回进片晶圆或 None。

        LOAD 的目标是配方，机械手动作的目标是端口。仅 LOAD 返回所选晶圆。
        """
        _require((action, target) in self.candidates(head), "无效动作或设备忙碌")
        if action == "WAIT":
            return
        if head == "EFEM":
            return self.load(target) if action == "LOAD" else self.exit()
        robot = self.tm[head]
        robot.endpoint = target
        if action != "ROTATE":
            self.locks.add(target)
        if action == "PICK":
            # 取片开始即停止就绪等待，物理位置与 WLC 在取片完成时再更新。
            robot.active_wafer = self.ports[target].active_wafer
            robot.active_wafer.ready = None
        robot.enter(action, self.now, robot.action_durations_s[action])

    def _end_tm(self, robot):
        """输入为动作到期的机械手 robot，结算交接和驻留时间，更新朝向并返回 None。"""
        wafer = robot.active_wafer
        port_id = robot.endpoint
        port = self.ports[port_id]
        if robot.mode != "ROTATE":
            self.locks.remove(port_id)
        if robot.mode == "PICK":
            port.active_wafer = None
            wafer.location = robot.device_id
            if isinstance(port, PM):
                overtime_s = max(0, self.now - wafer.deadline)
                self.residence_log.append((wafer.wid, port_id, overtime_s))
                wafer.deadline = None
                if port.healthy:
                    port.enter("CLEAN", self.now, port.clean_s)
                else:
                    # 取片途中发生故障，本次取片仍完成，恢复后须执行完整清洁。
                    port.paused_remaining_s = port.clean_s
                    port.enter("PAUSED_CLEAN", self.now)
            elif isinstance(port, BufferSlot):
                port.enter("EMPTY", self.now)
        elif robot.mode == "PLACE":
            # 放片结束时目的腔仍故障，机械手继续持片，可重新选择目标。
            if not isinstance(port, PM) or port.healthy:
                wafer.location = port_id
                robot.active_wafer = None
                port.active_wafer = wafer
                if isinstance(port, PM):
                    process_duration_s = self.recipes[wafer.recipe][port.recipe_time_index]
                    port.enter("PROCESS", self.now, process_duration_s)
                elif isinstance(port, BufferSlot):
                    port.enter("BUFFER", self.now, port.buffer_duration_s)
        robot.facing = port_id
        robot.endpoint = None
        robot.enter("IDLE", self.now)

    def next_event(self):
        release = [w.release for w in self.foup.wafers.values() if w.release > self.now]
        phase = self.efem_due-self.efem.placement_time
        if self.efem._current_operation is EFEMState.LOADING and phase > self.now:
            release.append(phase)
        return min(self.efem_due, *(d.due for d in (*self.ports.values(), *self.tm.values())),
                   *release)

    def advance(self, until=None):
        end = self.next_event() if until is None else until
        _require(isfinite(end) and end >= self.now, "没有后续事件或时间非法")
        while (t := self.next_event()) <= end:
            self.now = t
            for p in self.ports.values():
                if p.due == t:
                    p.complete(t)
            for r in self.tm.values():
                if r.due == t:
                    self._end_tm(r)
            if self.efem_due == t:
                self._end_efem()
        self.now = end


    def entry_counts(self):
        result = {k:[0,0,0] for k in self.recipes}
        for w in self.foup.wafers.values():
            row = result[w.recipe]
            if w.returned:
                row[2] += 1
            elif w.wid in self.foup._waiting_wafer_ids:
                row[0] += 1
                row[1] += int(w.release <= self.now)
        return result

    def observe(self):
        """保留 V2.0 兼容入口。"""
        from environment.observation import observe
        return observe(self)
