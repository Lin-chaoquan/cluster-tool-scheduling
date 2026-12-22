"""工艺兼容及设备动作条件。"""
from .device_models import PM, BufferSlot, LL, EFEMState


class CandidateRules:
    def _destination(self, robot, name):
        """输入为持片机械手 robot 和端口编号 name，返回该端口是否符合当前晶圆的工艺路径。

        允许提前旋转到兼容端口，实际放片前再检查槽位和预约。
        """
        wafer = robot.active_wafer
        port = self.ports[name]
        if isinstance(port, PM):
            # PM1～PM4 接收未加工晶圆，PM5～PM9 接收已完成第一阶段的晶圆。
            required_stage = 0 if port.recipe_time_index < 4 else 1
            process_duration_s = self.recipes[wafer.recipe][port.recipe_time_index]
            return wafer.stage == required_stage and port.healthy and process_duration_s > 0
        if isinstance(port, LL):
            return name == "LL-B" and wafer.stage == 2
        return (name.endswith(".IN") and robot.device_id == "TMA" and wafer.stage == 1
                or name.endswith(".OUT") and robot.device_id == "TMB" and wafer.stage == 2)

    def candidates(self, head):
        """返回本机可执行候选。忙碌头返回空列表。全局死锁分析由外层处理。"""
        if head == "EFEM":
            e = self.efem
            if e.state != EFEMState.IDLE.value:
                return []
            out = [("WAIT", None)]
            if e.load_allowed and not self.ll["LL-A"].active_wafer:
                out += [("LOAD", k) for k, counts in self.entry_counts().items() if counts[1]]
            if e.unload_allowed and self.ll["LL-B"].active_wafer:
                out.append(("EXIT", None))
            return out
        r = self.tm[head]
        if r.mode != "IDLE":
            return []
        out = [("WAIT", None)]
        for name in r.reach:
            p = self.ports[name]
            if not r.is_holding:
                if name in self.locks or not p.active_wafer:
                    continue
                if (isinstance(p, PM) and p.mode == "DONE" and p.healthy
                        or name == "LL-A" and p.is_vacuum
                        or isinstance(p, BufferSlot) and p.mode == "READY"
                        and name.endswith(".OUT" if head == "TMA" else ".IN")):
                    out.append(("PICK", name))
            elif self._destination(r, name):
                if r.facing != name:
                    out.append(("ROTATE", name))
                elif (name not in self.locks and not p.active_wafer
                      and p.mode in ("IDLE", "EMPTY", "VAC")):
                    out.append(("PLACE", name))
        return out
