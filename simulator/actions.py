"""仿真器接收的动作指令。动作名与设备状态及已发生事件独立。"""
from enum import StrEnum


class Action(StrEnum):
    LOAD = "LOAD"
    EXIT = "EXIT"
    PICK = "PICK"
    ROTATE = "ROTATE"
    PLACE = "PLACE"
    WAIT = "WAIT"
    # 仍是原来的机械动作。LAST 在本片交接后结束本侧装卸，REFILL 预告取一片后补位。
    LOAD_LAST = "LOAD_LAST"
    LOAD_REFILL = "LOAD_REFILL"
    RELOAD = "RELOAD"
    RELOAD_LAST = "RELOAD_LAST"
    RELOAD_REFILL = "RELOAD_REFILL"
    PLACE_LAST = "PLACE_LAST"
    EXIT_LAST = "EXIT_LAST"

    @property
    def operation(self) -> "Action":
        """统一到设备执行的动作，预约和计时与批次标志无关。"""
        if self in (Action.LOAD_LAST, Action.LOAD_REFILL, Action.RELOAD,
                    Action.RELOAD_LAST, Action.RELOAD_REFILL):
            return Action.LOAD
        if self is Action.PLACE_LAST:
            return Action.PLACE
        if self is Action.EXIT_LAST:
            return Action.EXIT
        return self


ACTUATOR_IDS = ("EFEM", "TMA", "TMB")
