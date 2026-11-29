"""
Blocking analysis for FIFO-ordered spin locks.

[PAPER] Son Dinh, Jing Li, Kunal Agrawal, Chris Gill, Chenyang Lu,
"Blocking Analysis for Spin Locks in Real-Time Parallel Tasks",
IEEE TPDS 29(4), 2018.

Protocol model (Section 2):
  * every shared resource is protected by a distinct spin lock;
  * a thread that finds the lock held SPINS NON-PREEMPTIVELY until its turn;
  * threads also run NON-PREEMPTIVELY inside critical sections;
  * outside critical sections and spinning, threads are preemptible;
  * critical sections are not nested;
  * requests to a resource are granted in FIFO order.

Blocking has two components (Definitions 1 and 2):

    BC_i  work blocking          total spinning summed over ALL cores of t_i
    BL_i  critical-path blocking spinning accumulated along ANY SINGLE path

They enter core sizing through inflated work and inflated critical path:

    [PAPER] Lemma 2 / Equation (1)
        n_i = ceil( (C_i + BC_i - L_i - BL_i) / (D_i - L_i - BL_i) )

which is Lemma 1 applied to the hypothetical DAG whose nodes are inflated
by their spinning times. Note it needs D_i > L_i + BL_i.

Symbols
    R_iq   number of requests of task i to resource q
    F_iq   maximum length of one critical section of task i on q
    n_i    dedicated cores of task i
    Y      number of requests to q on a single path of task i

[INTEGRATION] CONTENTION SCOPE. Dinh assumes one shared-memory
multiprocessor, so every task contends with every other. This project
places whole tasks on physically separate machines, and a spin lock cannot
be held across machines: a task on Edge1 and a task on Local do not
actually serialize on the same lock. Contention is therefore scoped to
tasks sharing an execution domain, supplied by the caller as the contention
set. Passing all tasks reproduces the paper's single-platform assumption.
This is a project decision, not a result from the paper - cross-server
resource sharing is not covered by Dinh's analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

from model import Task


# =====================================================================
# Task-level quantities
# =====================================================================

def request_count(task: Task, resource_id: int) -> int:
    """R_iq: number of requests of this task to resource q."""

    return task.access_count(resource_id)


def max_critical_section(task: Task, resource_id: int) -> float:
    """
    F_iq: maximum length of one critical section of task i on resource q.

    Unit-speed work. Callers analysing a task on a faster server must scale
    it, exactly as C and L are scaled.
    """

    lengths = [
        segment.length
        for node in task.real_nodes()
        for segment in node.segments
        if segment.resource_id == resource_id
    ]

    return max(lengths) if lengths else 0.0


def njobs(
    task: Task,
    interval: float,
    response_time: Optional[float] = None,
) -> int:
    """
    [PAPER] njobs(t_j, t) = ceil( (t + r_j) / T_j )

    the maximum number of jobs of t_j pending in an interval of length t,
    where r_j is the response time of t_j. With implicit deadlines and a
    schedulable task, r_j <= D_j = T_j, so D_j is the safe default.
    """

    if response_time is None:
        response_time = task.deadline

    return max(
        1,
        math.ceil((interval + response_time) / task.period),
    )


# =====================================================================
# Section 4: intra-task blocking
# =====================================================================

def intra_task_work_blocking(
    requests: int,
    cores: int,
    length: float,
) -> float:
    """
    [PAPER] Lemma 3:

        Intra_Wb = [ min(R_iq, n_i) * (min(R_iq, n_i) - 1) / 2
                     + (n_i - 1) * max(R_iq - n_i, 0) ] * F_iq

    A request of t_i can wait for at most n_i - 1 other requests of the same
    task, because the job has only n_i cores.
    """

    capped = min(requests, cores)

    return (
        capped * (capped - 1) / 2.0
        + (cores - 1) * max(requests - cores, 0)
    ) * length


def intra_task_cp_blocking(
    path_requests: int,
    requests: int,
    cores: int,
    length: float,
) -> float:
    """
    [PAPER] Lemma 4:

        Intra_Cpb(Y) = min{ (n_i - 1) * Y, R_iq - Y } * F_iq

    Only one processor executes nodes on a given path, so each of the Y
    requests on that path can be blocked by at most n_i - 1 concurrent
    requests of the same task; and at most R_iq - Y requests exist off the
    path to do the blocking.
    """

    return min(
        (cores - 1) * path_requests,
        requests - path_requests,
    ) * length


# =====================================================================
# Section 5.1: inter-task blocking, FIFO order
# =====================================================================

def inter_task_work_blocking(
    own_requests: int,
    own_cores: int,
    other_cores: int,
    other_requests: int,
    other_jobs: int,
    other_length: float,
) -> float:
    """
    [PAPER] Lemma 5:

        Inter_Wb_Fifo(t_j) = min{ R_iq * n_j,
                                  njobs(t_j, D_i) * R_jq * n_i } * F_jq
    """

    return min(
        own_requests * other_cores,
        other_jobs * other_requests * own_cores,
    ) * other_length


def inter_task_cp_blocking(
    path_requests: int,
    other_cores: int,
    other_requests: int,
    other_jobs: int,
    other_length: float,
) -> float:
    """
    [PAPER] Lemma 6, the per-interfering-task term of

        Inter_Cpb_Fifo(Y) = sum_j min{ n_j * Y,
                                       njobs(t_j, D_i) * R_jq } * F_jq
    """

    return min(
        other_cores * path_requests,
        other_jobs * other_requests,
    ) * other_length


# =====================================================================
# Section 6.1: overall FIFO bounds
# =====================================================================

@dataclass(frozen=True)
class TaskBlocking:
    """BC_i and BL_i for one task, with a per-resource breakdown."""

    task_id: int
    work_blocking: float
    critical_path_blocking: float

    per_resource_work: Dict[int, float] = field(default_factory=dict)
    per_resource_path: Dict[int, float] = field(default_factory=dict)


def work_blocking(
    task: Task,
    cores: Dict[int, int],
    contenders: Sequence[Task],
) -> Tuple[float, Dict[int, float]]:
    """
    [PAPER] Theorem 11:

        BC_i <= sum_{q in Q_i} [ Intra_Wb + sum_{j != i} Inter_Wb_Fifo(t_j) ]
    """

    total = 0.0
    breakdown: Dict[int, float] = {}

    own_cores = cores[task.id]

    for resource_id in task.resources_used:

        own_requests = request_count(task, resource_id)
        own_length = max_critical_section(task, resource_id)

        amount = intra_task_work_blocking(
            own_requests, own_cores, own_length
        )

        for other in contenders:

            if other.id == task.id:
                continue

            other_requests = request_count(other, resource_id)

            if other_requests == 0:
                continue

            amount += inter_task_work_blocking(
                own_requests=own_requests,
                own_cores=own_cores,
                other_cores=cores[other.id],
                other_requests=other_requests,
                other_jobs=njobs(other, task.deadline),
                other_length=max_critical_section(other, resource_id),
            )

        breakdown[resource_id] = amount
        total += amount

    return total, breakdown


def critical_path_blocking(
    task: Task,
    cores: Dict[int, int],
    contenders: Sequence[Task],
) -> Tuple[float, Dict[int, float]]:
    """
    [PAPER] Theorem 12:

        BL_i <= sum_{q in Q_i} max_{Y in [1, R_iq]}
                    [ Intra_Cpb(Y) + Inter_Cpb_Fifo(Y) ]

    As Y grows the intra-task term shrinks and the inter-task term grows, so
    the maximum over Y is taken explicitly rather than assumed at an
    endpoint.
    """

    total = 0.0
    breakdown: Dict[int, float] = {}

    own_cores = cores[task.id]

    for resource_id in task.resources_used:

        own_requests = request_count(task, resource_id)
        own_length = max_critical_section(task, resource_id)

        if own_requests == 0:
            continue

        best = 0.0

        for path_requests in range(1, own_requests + 1):

            amount = intra_task_cp_blocking(
                path_requests, own_requests, own_cores, own_length
            )

            for other in contenders:

                if other.id == task.id:
                    continue

                other_requests = request_count(other, resource_id)

                if other_requests == 0:
                    continue

                amount += inter_task_cp_blocking(
                    path_requests=path_requests,
                    other_cores=cores[other.id],
                    other_requests=other_requests,
                    other_jobs=njobs(other, task.deadline),
                    other_length=max_critical_section(
                        other, resource_id
                    ),
                )

            best = max(best, amount)

        breakdown[resource_id] = best
        total += best

    return total, breakdown


def blocking_for(
    task: Task,
    cores: Dict[int, int],
    contenders: Sequence[Task],
) -> TaskBlocking:
    """BC_i and BL_i together."""

    work, work_parts = work_blocking(task, cores, contenders)
    path, path_parts = critical_path_blocking(task, cores, contenders)

    return TaskBlocking(
        task_id=task.id,
        work_blocking=work,
        critical_path_blocking=path,
        per_resource_work=work_parts,
        per_resource_path=path_parts,
    )


# =====================================================================
# Lemma 2 / Equation (1), and Algorithm 1
# =====================================================================

def required_cores_with_blocking(
    work: float,
    span: float,
    deadline: float,
    work_blocking_time: float,
    path_blocking_time: float,
) -> Optional[int]:
    """
    [PAPER] Lemma 2 / Equation (1):

        n_i = ceil( (C_i + BC_i - L_i - BL_i) / (D_i - L_i - BL_i) )

    Returns None when D_i <= L_i + BL_i, i.e. the inflated critical path
    alone already misses the deadline. Algorithm 1 line 10-11 declares the
    task set unschedulable in that case.
    """

    inflated_span = span + path_blocking_time

    if inflated_span >= deadline:
        return None

    return max(
        1,
        math.ceil(
            (work + work_blocking_time - inflated_span)
            / (deadline - inflated_span)
        ),
    )


@dataclass(frozen=True)
class FifoBlocking:
    """Blocking and core demand for one task at the fixed point."""

    task_id: int
    cores: int
    work_blocking: float
    critical_path_blocking: float

    inflated_work: float
    inflated_span: float


@dataclass
class FifoFixedPointResult:
    """Outcome of Algorithm 1."""

    schedulable: bool
    iterations: int = 0
    cores: Dict[int, int] = field(default_factory=dict)
    blocking: Dict[int, FifoBlocking] = field(default_factory=dict)
    reason: str = ""

    @property
    def total_cores(self) -> int:
        return sum(self.cores.values())


def fifo_fixed_point(
    tasks: Sequence[Task],
    available_cores: int,
    initial_cores: Dict[int, int],
    contention_sets: Optional[Dict[int, Sequence[Task]]] = None,
    scaled: Optional[Dict[int, Tuple[float, float]]] = None,
    max_iterations: int = 100,
) -> FifoFixedPointResult:
    """
    [PAPER] Algorithm 1, ISSCHEDULABLE.

        5   n_i = ceil((C_i - L_i)/(D_i - L_i))          (no blocking)
        7   loop
        9     BC_i, BL_i = CALCULATEBLOCK(...)
        10    if L_i + BL_i >= D_i: unschedulable
        13    n'_i = ceil((C_i + BC_i - L_i - BL_i)/(D_i - L_i - BL_i))
        15    if sum n'_i > m: unschedulable
        18    if no assignment changed: schedulable
        22    n_i = max(n_i, n'_i)      <- never decrease

    Line 22 is the paper's explicit rule: "If at any step, the new
    calculated n_i is ever smaller, we keep the previous value", because the
    dependency between blocking and core allocation is not monotone. Keeping
    the larger value is safe and makes the iteration terminate.

    ``initial_cores`` is the no-blocking allocation, i.e. Lemma 1 applied
    per task. ``scaled`` optionally supplies (C, L) per task already scaled
    to the server hosting that task; without it the unit-speed C and L are
    used.
    """

    cores = dict(initial_cores)

    contention_sets = contention_sets or {
        task.id: list(tasks) for task in tasks
    }

    def work_and_span(task: Task) -> Tuple[float, float]:
        if scaled is not None and task.id in scaled:
            return scaled[task.id]
        return task.wcet, task.critical_path_length

    for iteration in range(1, max_iterations + 1):

        updated: Dict[int, int] = {}
        blocking: Dict[int, FifoBlocking] = {}

        for task in tasks:

            amounts = blocking_for(
                task,
                cores,
                contention_sets[task.id],
            )

            work, span = work_and_span(task)

            needed = required_cores_with_blocking(
                work,
                span,
                task.deadline,
                amounts.work_blocking,
                amounts.critical_path_blocking,
            )

            if needed is None:
                return FifoFixedPointResult(
                    schedulable=False,
                    iterations=iteration,
                    cores=cores,
                    reason=(
                        f"task {task.id}: inflated critical path "
                        f"L+BL = {span + amounts.critical_path_blocking:.3f} "
                        f">= D = {task.deadline:g}"
                    ),
                )

            updated[task.id] = needed
            blocking[task.id] = FifoBlocking(
                task_id=task.id,
                cores=needed,
                work_blocking=amounts.work_blocking,
                critical_path_blocking=amounts.critical_path_blocking,
                inflated_work=work + amounts.work_blocking,
                inflated_span=span + amounts.critical_path_blocking,
            )

        if sum(updated.values()) > available_cores:
            return FifoFixedPointResult(
                schedulable=False,
                iterations=iteration,
                cores=updated,
                blocking=blocking,
                reason=(
                    f"total core demand {sum(updated.values())} exceeds "
                    f"{available_cores} available"
                ),
            )

        # Line 22: never decrease an allocation.
        raised = {
            task_id: max(cores[task_id], updated[task_id])
            for task_id in cores
        }

        if raised == cores:
            return FifoFixedPointResult(
                schedulable=True,
                iterations=iteration,
                cores=cores,
                blocking=blocking,
            )

        cores = raised

    return FifoFixedPointResult(
        schedulable=False,
        iterations=max_iterations,
        cores=cores,
        reason=f"no fixed point within {max_iterations} iterations",
    )
