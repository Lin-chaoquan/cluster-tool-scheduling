"""只读诊断当前现场能否继续，不代发动作，不使用未来故障表。"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .actions import Action
from .constraints import can_transfer_after_rotation, is_destination

if TYPE_CHECKING:
    from .simulator import ClusterToolSimulator


def _wait_graph(simulator: ClusterToolSimulator) -> dict[str, list[str]]:
    """仅在没有在途进展和有效交接时建图。持片者列出全部备选目的地。"""
    graph = {}
    for robot_id, robot in simulator.transfer_modules.items():
        if robot.is_holding_wafer:
            graph[robot_id] = [
                port_id for port_id in robot.reachable_port_ids
                if port_id in simulator.topology.place_ports[robot_id]
                and is_destination(simulator, robot_id, port_id)
            ]
        for port_id in sorted(simulator.topology.pick_ports[robot_id]):
            port = simulator.ports[port_id]
            if port.can_release_wafer():
                graph[port_id] = [robot_id]
    if simulator.foup.waiting_count:
        graph["EFEM"] = [simulator.topology.load_port_id]
    if simulator.efem.unload_lock.current_wafer is not None:
        graph[simulator.topology.unload_port_id] = ["EFEM"]
    return graph


def _closed_groups(graph: dict[str, list[str]]) -> list[list[str]]:
    """找互相等待且所有备选出口均在组内的资源。单条环路不足以证明封闭。"""
    def reachable(start):
        seen, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph.get(node, ()))
        return seen

    paths = {node: reachable(node) for node in graph}
    groups = []
    for node, targets in paths.items():
        if len(targets) > 1 and node == min(targets) and all(
            node in paths.get(target, ()) for target in targets
        ):
            groups.append(sorted(targets))
    return groups


def describe_progress(simulator: ClusterToolSimulator, candidates: dict) -> dict:
    """先查有效事件，再看直接交接和必要转向，最后报告静止现场的等待关系。"""
    if simulator.is_finished():
        return {"status": "finished"}
    if simulator.has_pending_work():
        return {"status": "pending_event"}
    if any(action not in (Action.WAIT, Action.ROTATE)
           for choices in candidates.values() for action, _ in choices):
        return {"status": "action_available"}
    if any(action == Action.ROTATE and can_transfer_after_rotation(simulator, name, target)
           for name, choices in candidates.items() for action, target in choices):
        return {"status": "rotation_required"}

    graph = _wait_graph(simulator)
    return {
        "status": "blocked",
        "waiting_for": graph,
        "closed_groups": _closed_groups(graph),
        "faulted_pms": [key for key, pm in simulator.process_modules.items() if pm.is_faulted],
        "unfinished_wafer_ids": [key for key, wafer in simulator.wafers.items()
                                 if not wafer.is_returned and wafer.location_id != "ISOLATED"],
    }
