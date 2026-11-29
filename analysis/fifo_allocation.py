"""
FIFO-aware allocation: no-lock placement, then Dinh's blocking-aware
re-sizing.

[PAPER] Dinh et al. Algorithm 1 holds the task-to-core assignment structure
fixed and iterates only on the NUMBER of cores per task. It has no notion
of choosing between machines.

[INTEGRATION] This project must also choose a server per task. The two are
separated rather than solved jointly:

    phase 1   no-lock allocation (allocate_taskset) picks a server and an
              initial cluster size for every task -- Lemma 1 sizing.
    phase 2   contention sets are derived from that placement, and Dinh's
              Algorithm 1 re-sizes the clusters with blocking accounted.
    phase 3   the enlarged clusters are re-checked against each server's
              capacity.

Phase 1 is not revisited when phase 2 enlarges a cluster: a task is never
moved to a different server because blocking grew. Solving placement and
blocking jointly is a harder problem that no supplied paper addresses, and
doing it silently would be an invented heuristic. A task whose enlarged
cluster no longer fits is reported as unschedulable, which is the
conservative answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from allocation import (
    AllocationPlan,
    ExecutionMode,
    allocate_taskset,
)
from allocation.offload import OffloadModel
from model import Server, Task, TaskSet, group_by_server

from .fifo_spin import FifoBlocking, FifoFixedPointResult, fifo_fixed_point


@dataclass
class FifoAllocationResult:
    """Outcome of the two-phase FIFO-aware allocation."""

    schedulable: bool

    plan: Optional[AllocationPlan] = None
    cores: Dict[int, int] = field(default_factory=dict)
    blocking: Dict[int, FifoBlocking] = field(default_factory=dict)

    no_lock_cores: Dict[int, int] = field(default_factory=dict)
    iterations: int = 0
    reason: str = ""

    @property
    def extra_cores(self) -> int:
        """Processors added by blocking, over the no-lock allocation."""

        return sum(
            self.cores.get(task_id, 0) - baseline
            for task_id, baseline in self.no_lock_cores.items()
        )


def contention_sets_by_server(
    taskset: TaskSet,
    plan: AllocationPlan,
) -> Dict[int, List[Task]]:
    """
    [INTEGRATION] Tasks contend only with tasks placed on the SAME server.

    A spin lock lives in shared memory. Two tasks on physically separate
    machines cannot serialize on one lock, so counting them as contenders
    would inflate blocking for an interaction that does not exist. The
    flip side is that a logical resource shared across servers is NOT
    covered by Dinh's analysis at all - see the diagnostics below.
    """

    by_server: Dict[Optional[int], List[Task]] = {}

    for task in taskset.tasks:
        placement = plan.placement_for(task.id)

        if placement is None:
            continue

        by_server.setdefault(placement.server_id, []).append(task)

    return {
        task.id: by_server[plan.placement_for(task.id).server_id]
        for task in taskset.tasks
        if plan.placement_for(task.id) is not None
    }


def cross_server_resources(
    taskset: TaskSet,
    plan: AllocationPlan,
) -> Dict[int, List[int]]:
    """
    Diagnostic: resource -> servers it is accessed from, when more than one.

    Reported, never repaired. Cross-server resource sharing is outside the
    scope of both Dinh and Jiang; the mapping is not altered because of it.
    """

    servers_per_resource: Dict[int, set] = {}

    for task in taskset.tasks:
        placement = plan.placement_for(task.id)

        if placement is None:
            continue

        for resource_id in task.resources_used:
            servers_per_resource.setdefault(
                resource_id, set()
            ).add(placement.server_id)

    return {
        resource_id: sorted(
            servers,
            key=lambda s: (s is not None, s),
        )
        for resource_id, servers in servers_per_resource.items()
        if len(servers) > 1
    }


def allocate_with_fifo_blocking(
    taskset: TaskSet,
    offload: Optional[OffloadModel] = None,
) -> FifoAllocationResult:
    """Phase 1 + phase 2 + phase 3; see the module docstring."""

    # -- phase 1: no-lock placement --------------------------------------
    plan = allocate_taskset(taskset, offload=offload)

    if not plan.feasible:
        return FifoAllocationResult(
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

    # Server-scaled C and L, so blocking is applied to the workload as it
    # runs on the chosen machine.
    scaled = {
        task_id: (placement.scaled_work, placement.scaled_critical_path)
        for task_id, placement in plan.placements.items()
    }

    # -- phase 2: Dinh's Algorithm 1 -------------------------------------
    outcome: FifoFixedPointResult = fifo_fixed_point(
        tasks=taskset.tasks,
        available_cores=len(taskset.cores),
        initial_cores=initial,
        contention_sets=contention_sets_by_server(taskset, plan),
        scaled=scaled,
    )

    if not outcome.schedulable:
        return FifoAllocationResult(
            schedulable=False,
            plan=plan,
            no_lock_cores=initial,
            cores=outcome.cores,
            iterations=outcome.iterations,
            reason=outcome.reason,
        )

    # -- phase 3: do the enlarged clusters still fit their servers? -------
    servers = {server.id: server for server in group_by_server(taskset.cores)}
    demand: Dict[Optional[int], int] = {}

    for task_id, placement in plan.placements.items():

        needed = outcome.cores[task_id]

        if placement.execution_mode is ExecutionMode.SEQUENTIAL and needed <= 1:
            # Still sequential; it keeps its P-EDF partition.
            continue

        demand[placement.server_id] = (
            demand.get(placement.server_id, 0) + needed
        )

    for server_id, needed in demand.items():
        capacity = servers[server_id].num_cores

        if needed > capacity:
            return FifoAllocationResult(
                schedulable=False,
                plan=plan,
                no_lock_cores=initial,
                cores=outcome.cores,
                blocking=outcome.blocking,
                iterations=outcome.iterations,
                reason=(
                    f"after FIFO blocking, {servers[server_id].name} needs "
                    f"{needed} processors but has {capacity}"
                ),
            )

    return FifoAllocationResult(
        schedulable=True,
        plan=plan,
        cores=outcome.cores,
        blocking=outcome.blocking,
        no_lock_cores=initial,
        iterations=outcome.iterations,
    )
