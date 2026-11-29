"""
Task-set allocation: choose a server for every DAG and commit processors.

Consumes the pure per-(task, server) candidates from ``candidate.py`` and
turns them into one frozen plan.

TASK ORDER
----------
[PAPER] Voudouris Algorithm 2 re-evaluates every unassigned DAG at every
iteration and commits the one with the largest cluster value, i.e. it
places the most demanding DAG first while the platform is still rich.

[INTEGRATION] Cluster value is a processor-value quantity and does not
exist on the default homogeneous path, so it cannot be the key here. This
allocator keeps Algorithm 2's PRINCIPLE - hardest first - with a
deterministic key available on the homogeneous path:

    1. descending peak processor demand (max over servers of the cores the
       task would need)
    2. descending utilization
    3. ascending task id

The order is computed once, not re-derived each iteration. That is a
deliberate simplification over Algorithm 2's dynamic re-evaluation: it is
cheaper, deterministic, and adequate for a baseline. It is isolated in
``allocation_order`` so it can be replaced without touching anything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from model import Server, Task, TaskSet, group_by_server
from model.wcet import DEFAULT_WCET_MODEL, WcetModel

from .candidate import (
    AllocationStrategy,
    CandidateAllocation,
    ExecutionMode,
    PlatformState,
    SequentialCorePolicy,
    evaluate_task_on_all_servers,
    select_candidate,
)
from .homogeneous import required_cores, scaled_span, scaled_work, utilization
from .offload import NoOffloadCost, OffloadModel


@dataclass(frozen=True)
class TaskPlacement:
    """The frozen decision for one task."""

    task_id: int
    server_id: Optional[int]
    server_name: str
    execution_mode: ExecutionMode
    core_ids: Tuple[int, ...]

    scaled_work: float
    scaled_critical_path: float
    compute_bound: float
    offload_delay: float
    end_to_end_bound: float

    @property
    def num_processors(self) -> int:
        return len(self.core_ids)

    @property
    def home_core(self) -> int:
        """
        Representative processor.

        For SEQUENTIAL this is the P-EDF partition. For FEDERATED it is
        only a bookkeeping handle for the runtime's ready queue: every
        processor of the cluster shares one queue, so this does NOT pin any
        vertex anywhere.
        """
        return self.core_ids[0]


@dataclass
class AllocationPlan:
    """Result of allocating a whole task set."""

    placements: Dict[int, TaskPlacement] = field(default_factory=dict)
    unplaced: Dict[int, str] = field(default_factory=dict)
    state: PlatformState = field(default_factory=PlatformState)
    order: Tuple[int, ...] = ()

    @property
    def feasible(self) -> bool:
        return not self.unplaced

    @property
    def num_federated(self) -> int:
        return sum(
            1
            for placement in self.placements.values()
            if placement.execution_mode is ExecutionMode.FEDERATED
        )

    @property
    def num_sequential(self) -> int:
        return sum(
            1
            for placement in self.placements.values()
            if placement.execution_mode is ExecutionMode.SEQUENTIAL
        )

    @property
    def reserved_cores(self) -> int:
        return len(self.state.reserved)

    def clusters(self) -> Dict[int, Tuple[int, ...]]:
        """task_id -> dedicated cluster, federated tasks only."""

        return {
            task_id: placement.core_ids
            for task_id, placement in self.placements.items()
            if placement.execution_mode is ExecutionMode.FEDERATED
        }

    def placement_for(self, task_id: int) -> Optional[TaskPlacement]:
        return self.placements.get(task_id)


def peak_processor_demand(
    task: Task,
    servers: Sequence[Server],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> int:
    """
    Largest cluster this task could need on any server.

    Used only to order tasks; the real sizing happens in candidate
    evaluation.
    """

    worst = 0

    for server in servers:
        reference = server.cores[0]

        need = required_cores(
            scaled_work(task, reference, model),
            scaled_span(task, reference, model),
            task.deadline,
        )

        if need is None:
            return 1 << 30      # infeasible everywhere: place first, fail fast

        worst = max(worst, need)

    return worst


def allocation_order(
    tasks: Sequence[Task],
    servers: Sequence[Server],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> List[Task]:
    """Hardest first; see the module docstring."""

    return sorted(
        tasks,
        key=lambda task: (
            -peak_processor_demand(task, servers, model),
            -task.utilization,
            task.id,
        ),
    )


def allocate_taskset(
    taskset: TaskSet,
    model: WcetModel = DEFAULT_WCET_MODEL,
    offload: Optional[OffloadModel] = None,
    strategy: AllocationStrategy = AllocationStrategy.HOMOGENEOUS,
    sequential_policy: SequentialCorePolicy = (
        SequentialCorePolicy.PAPER_FIRST_FIT
    ),
) -> AllocationPlan:
    """
    Allocate every task, committing processors as decisions are frozen.

    Candidate evaluation stays pure: state is only mutated here, after a
    server has been selected for a task.
    """

    offload = offload or NoOffloadCost()
    servers = group_by_server(taskset.cores)

    plan = AllocationPlan()
    ordered = allocation_order(taskset.tasks, servers, model)
    plan.order = tuple(task.id for task in ordered)

    for task in ordered:

        candidates = evaluate_task_on_all_servers(
            task,
            servers,
            plan.state,
            model=model,
            offload=offload,
            strategy=strategy,
            sequential_policy=sequential_policy,
        )

        chosen = select_candidate(candidates)

        if chosen is None:
            plan.unplaced[task.id] = "; ".join(
                f"{candidate.server_name}: {candidate.rejection_reason}"
                for candidate in candidates
            )
            continue

        _commit(plan, task, chosen, taskset, model)

    return plan


def _commit(
    plan: AllocationPlan,
    task: Task,
    candidate: CandidateAllocation,
    taskset: TaskSet,
    model: WcetModel,
) -> None:

    if candidate.execution_mode is ExecutionMode.FEDERATED:
        plan.state.reserve_cluster(task.id, candidate.core_ids)
    else:
        core = taskset.core(candidate.core_ids[0])
        plan.state.add_sequential(
            task.id,
            core.id,
            utilization(task, core, model),
        )

    plan.placements[task.id] = TaskPlacement(
        task_id=task.id,
        server_id=candidate.server_id,
        server_name=candidate.server_name,
        execution_mode=candidate.execution_mode,
        core_ids=candidate.core_ids,
        scaled_work=candidate.scaled_work,
        scaled_critical_path=candidate.scaled_critical_path,
        compute_bound=candidate.predicted_compute_bound,
        offload_delay=candidate.offload_delay,
        end_to_end_bound=candidate.predicted_end_to_end_bound,
    )
