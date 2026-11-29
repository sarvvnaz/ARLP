"""
LPP-aware allocation: no-lock placement, then Jiang's iterative re-sizing.

Structurally identical to analysis/fifo_allocation.py so the two protocols
are compared on the SAME placement and the SAME task sets, with only the
synchronization analysis differing. See that module for why placement and
blocking are separated into phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from allocation import AllocationPlan, ExecutionMode, allocate_taskset
from allocation.offload import OffloadModel
from model import TaskSet, group_by_server

from .fifo_allocation import contention_sets_by_server
from .lpp import LppBlocking, LppFixedPointResult, lpp_fixed_point


@dataclass
class LppAllocationResult:
    """Outcome of the two-phase LPP-aware allocation."""

    schedulable: bool

    plan: Optional[AllocationPlan] = None
    cores: Dict[int, int] = field(default_factory=dict)
    blocking: Dict[int, LppBlocking] = field(default_factory=dict)

    no_lock_cores: Dict[int, int] = field(default_factory=dict)
    iterations: int = 0
    reason: str = ""

    @property
    def extra_cores(self) -> int:
        return sum(
            self.cores.get(task_id, 0) - baseline
            for task_id, baseline in self.no_lock_cores.items()
        )


def allocate_with_lpp_blocking(
    taskset: TaskSet,
    offload: Optional[OffloadModel] = None,
    overhead: float = 0.0,
) -> LppAllocationResult:
    """Phase 1 placement, phase 2 Jiang re-sizing, phase 3 capacity check."""

    plan = allocate_taskset(taskset, offload=offload)

    if not plan.feasible:
        return LppAllocationResult(
            schedulable=False,
            plan=plan,
            reason=(
                "no-lock allocation already failed: "
                + "; ".join(
                    f"T{task_id}" for task_id in sorted(plan.unplaced)
                )
            ),
        )

    initial = {
        task_id: placement.num_processors
        for task_id, placement in plan.placements.items()
    }

    scaled = {
        task_id: (placement.scaled_work, placement.scaled_critical_path)
        for task_id, placement in plan.placements.items()
    }

    outcome: LppFixedPointResult = lpp_fixed_point(
        tasks=taskset.tasks,
        available_cores=len(taskset.cores),
        initial_cores=initial,
        contention_sets=contention_sets_by_server(taskset, plan),
        scaled=scaled,
        overhead=overhead,
    )

    if not outcome.schedulable:
        return LppAllocationResult(
            schedulable=False,
            plan=plan,
            no_lock_cores=initial,
            cores=outcome.cores,
            blocking=outcome.blocking,
            iterations=outcome.iterations,
            reason=outcome.reason,
        )

    servers = {
        server.id: server for server in group_by_server(taskset.cores)
    }
    demand: Dict[Optional[int], int] = {}

    for task_id, placement in plan.placements.items():

        needed = outcome.cores[task_id]

        if placement.execution_mode is ExecutionMode.SEQUENTIAL and needed <= 1:
            continue

        demand[placement.server_id] = (
            demand.get(placement.server_id, 0) + needed
        )

    for server_id, needed in demand.items():
        capacity = servers[server_id].num_cores

        if needed > capacity:
            return LppAllocationResult(
                schedulable=False,
                plan=plan,
                no_lock_cores=initial,
                cores=outcome.cores,
                blocking=outcome.blocking,
                iterations=outcome.iterations,
                reason=(
                    f"after LPP blocking, {servers[server_id].name} needs "
                    f"{needed} processors but has {capacity}"
                ),
            )

    return LppAllocationResult(
        schedulable=True,
        plan=plan,
        cores=outcome.cores,
        blocking=outcome.blocking,
        no_lock_cores=initial,
        iterations=outcome.iterations,
    )
