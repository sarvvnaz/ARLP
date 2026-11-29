"""
Blocking / WCRT analysis for LPP, the Limited Pending Protocol.

[PAPER] Xu Jiang, Nan Guan, He Du, Weichen Liu, Wang Yi,
"Scheduling and Analysis of Parallel Real-Time Tasks with Semaphores",
DAC 2019.

Protocol model (Section 3):
  * suspension-based semaphores: a vertex that cannot get the lock is
    SUSPENDED and YIELDS ITS PROCESSOR (contrast with FIFO spinning, where
    the waiter keeps the core);
  * per-task queues RQ_i (ready, no lock) and HQ_i (ready, holding a lock),
    with HQ_i served first;
  * per-task-per-resource suspended queues SQ_i^q, per-resource pending
    queues PQ_q;
  * a global blocking factor B caps how many vertices of one task may be
    pending on or holding one lock at a time; the paper finds B = 1 best;
  * critical sections are non-nested; a lock holder runs non-preemptively.

Analysis (Section 4). The response time is bounded through "S-Idle time",
the processor idleness caused by suspension:

    [PAPER] Lemma 3   R_i <= (C_i + (m_i - 1) L_i + Gamma_i^S) / m_i
    [PAPER] Theorem 1 R_i <= (C_i + (m_i - 1) L_i + F_i) / m_i
                             + sum_{j != i} Delta_j

with, at the worst case x_q = 1 established in Lemma 9,

    [PAPER] Lemma 9   F_i     = sum_{q in Theta_i} ( SI(1)
                                  + m_i * sum_{j != i} SO_j(1) )
    [PAPER] Lemma 5   SI(1)   = (m_i - 1) (N_iq - 1) L_iq
    [PAPER] Lemma 8   SO_j(1) = ( eta_ij^q + (m_j - 1) Zstar_jq ) L_jq / m_j
    [PAPER] Lemma 7   Zstar_jq = min( eta_ij^q, N_iq )
    [PAPER]           Delta_j = sum_{q in Theta_j \\ Theta_i}
                                  eta_ij^q * L_jq / m_j
    [PAPER]           eta_ij^q = ceil( (D_i + D_j) / T_j ) * N_jq

Symbols map onto the same task data the FIFO analysis uses:
    N_iq  requests of task i to resource q   (Dinh's R_iq)
    L_iq  longest critical section of i on q (Dinh's F_iq)

[INTEGRATION] As with FIFO, contention is scoped to tasks sharing one
execution domain: a semaphore does not span physically separate machines.
See analysis/fifo_allocation.py for the reasoning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from model import Task

from .fifo_spin import max_critical_section, request_count


def inflated_critical_section(
    task: Task,
    resource_id: int,
    overhead: float = 0.0,
) -> float:
    """
    Critical-section length charged to a SUSPENSION-based protocol.

    [PAPER] Jiang et al., Section 6: "We set an overhead ratio alpha and
    inflate each L_{i,q} to L*_{i,q} = (1 + alpha) x L_{i,q}".

        L*_{i,q} = (1 + alpha) * L_{i,q}

    A suspending request pays two context switches - out of the processor
    when it suspends, back in when the lock is granted - which a spin lock
    never pays because it retains its processor. Inflating the request
    length is the paper's way of charging that.

    [INTEGRATION] Jiang applies this inflation to SEM-XU in Figure 4(f),
    not to LPP itself. LPP is also suspension-based and pays the same
    physical cost, so the same mechanism is applied here. alpha = 0
    reproduces the paper's overhead-free LPP results exactly.

    This is an EXPERIMENTAL overhead knob to be swept, not a mandatory part
    of the LPP analysis.
    """

    if overhead < 0:
        raise ValueError("context-switch overhead ratio must be >= 0")

    return (1.0 + overhead) * max_critical_section(task, resource_id)


# =====================================================================
# Interference counts
# =====================================================================

def eta(
    task: Task,
    other: Task,
    resource_id: int,
) -> int:
    """
    [PAPER] eta_ij^q = ceil( (D_i + D_j) / T_j ) * N_jq

    the maximum number of requests to q from tau_j that can contend with
    the analysed job of tau_i.
    """

    return (
        math.ceil(
            (task.deadline + other.deadline)
            / other.period
        )
        * request_count(other, resource_id)
    )


# =====================================================================
# S-Idle components
# =====================================================================

def intra_task_s_idle(
    requests: int,
    cores: int,
    length: float,
) -> float:
    """
    [PAPER] Lemma 5 at x_q = 1:

        SI(1) = (m_i - 1) * (N_iq - 1) * L_iq
    """

    return (cores - 1) * max(requests - 1, 0) * length


def inter_task_s_idle(
    interference: int,
    own_requests: int,
    other_cores: int,
    other_length: float,
) -> float:
    """
    [PAPER] Lemma 8 with Lemma 7 at x_q = 1:

        SO_j(1) = ( eta + (m_j - 1) * min(eta, N_iq) ) * L_jq / m_j
    """

    z_star = min(interference, own_requests)

    return (
        (interference + (other_cores - 1) * z_star)
        * other_length
        / other_cores
    )


def delta(
    task: Task,
    other: Task,
    cores: Dict[int, int],
    overhead: float = 0.0,
) -> float:
    """
    [PAPER] Delta_j = sum over resources used by tau_j but NOT by tau_i of
    eta_ij^q * L_jq / m_j.

    These are locks tau_i never touches, yet holding them still makes
    tau_j's processors unavailable in the paper's accounting.
    """

    own = set(task.resources_used)

    return sum(
        eta(task, other, resource_id)
        * inflated_critical_section(other, resource_id, overhead)
        / cores[other.id]
        for resource_id in other.resources_used
        if resource_id not in own
    )


# =====================================================================
# Theorem 1
# =====================================================================

@dataclass(frozen=True)
class LppBlocking:
    """WCRT components for one task under LPP."""

    task_id: int
    cores: int

    f_term: float
    delta_term: float
    response_bound: float

    per_resource_f: Dict[int, float] = field(default_factory=dict)


def f_term(
    task: Task,
    cores: Dict[int, int],
    contenders: Sequence[Task],
    overhead: float = 0.0,
) -> Tuple[float, Dict[int, float]]:
    """[PAPER] Lemma 9's F_i."""

    own_cores = cores[task.id]
    total = 0.0
    breakdown: Dict[int, float] = {}

    for resource_id in task.resources_used:

        own_requests = request_count(task, resource_id)
        own_length = inflated_critical_section(
            task, resource_id, overhead
        )

        amount = intra_task_s_idle(
            own_requests, own_cores, own_length
        )

        outer = 0.0

        for other in contenders:

            if other.id == task.id:
                continue

            if request_count(other, resource_id) == 0:
                continue

            outer += inter_task_s_idle(
                interference=eta(task, other, resource_id),
                own_requests=own_requests,
                other_cores=cores[other.id],
                other_length=inflated_critical_section(
                    other, resource_id, overhead
                ),
            )

        amount += own_cores * outer

        breakdown[resource_id] = amount
        total += amount

    return total, breakdown


def response_time_bound(
    task: Task,
    cores: Dict[int, int],
    contenders: Sequence[Task],
    work: Optional[float] = None,
    span: Optional[float] = None,
    overhead: float = 0.0,
) -> LppBlocking:
    """
    [PAPER] Theorem 1:

        R_i <= (C_i + (m_i - 1) L_i + F_i) / m_i + sum_{j != i} Delta_j

    ``work`` and ``span`` allow server-scaled C and L to be supplied.
    ``overhead`` is Jiang's context-switch ratio alpha; see
    inflated_critical_section.
    """

    own_cores = cores[task.id]

    total_work = task.wcet if work is None else work
    total_span = task.critical_path_length if span is None else span

    fi, breakdown = f_term(task, cores, contenders, overhead)

    delta_total = sum(
        delta(task, other, cores, overhead)
        for other in contenders
        if other.id != task.id
    )

    bound = (
        (total_work + (own_cores - 1) * total_span + fi)
        / own_cores
        + delta_total
    )

    return LppBlocking(
        task_id=task.id,
        cores=own_cores,
        f_term=fi,
        delta_term=delta_total,
        response_bound=bound,
        per_resource_f=breakdown,
    )


# =====================================================================
# Section 4.3: iterative core assignment
# =====================================================================

@dataclass
class LppFixedPointResult:
    """Outcome of the LPP core-assignment iteration."""

    schedulable: bool
    iterations: int = 0
    cores: Dict[int, int] = field(default_factory=dict)
    blocking: Dict[int, LppBlocking] = field(default_factory=dict)
    reason: str = ""

    @property
    def total_cores(self) -> int:
        return sum(self.cores.values())


def lpp_fixed_point(
    tasks: Sequence[Task],
    available_cores: int,
    initial_cores: Dict[int, int],
    contention_sets: Optional[Dict[int, Sequence[Task]]] = None,
    scaled: Optional[Dict[int, Tuple[float, float]]] = None,
    max_iterations: int = 100,
    overhead: float = 0.0,
) -> LppFixedPointResult:
    """
    [PAPER] Section 4.3:

      "Since the bound of R_i of tau_i in Theorem 1 depends on the number of
       processors assigned to other tasks, we can not compute m_i for each
       task tau_i directly. Instead, we present an algorithm to iteratively
       compute m_i for each task tau_i. Initially, we set
       m_i = ceil((C_i - L_i)/(D_i - L_i)) for each tau_i, which is the
       number of processors to make tau_i schedulable without considering
       the shared resources. Then we gradually increase m_i for each tau_i,
       until finding a set of m_i values for all tasks to make them all
       schedulable according to Theorem 1."

    Each round adds one processor to every task whose bound still exceeds
    its deadline, and stops when all bounds hold or the platform is
    exhausted.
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

        blocking: Dict[int, LppBlocking] = {}
        failing: List[int] = []

        for task in tasks:

            work, span = work_and_span(task)

            amounts = response_time_bound(
                task,
                cores,
                contention_sets[task.id],
                work=work,
                span=span,
                overhead=overhead,
            )

            blocking[task.id] = amounts

            if amounts.response_bound > task.deadline:
                failing.append(task.id)

        if not failing:
            return LppFixedPointResult(
                schedulable=True,
                iterations=iteration,
                cores=cores,
                blocking=blocking,
            )

        # Give each still-unschedulable task one more processor.
        for task_id in failing:
            cores[task_id] += 1

        if sum(cores.values()) > available_cores:
            return LppFixedPointResult(
                schedulable=False,
                iterations=iteration,
                cores=cores,
                blocking=blocking,
                reason=(
                    f"total core demand {sum(cores.values())} exceeds "
                    f"{available_cores} available"
                ),
            )

    return LppFixedPointResult(
        schedulable=False,
        iterations=max_iterations,
        cores=cores,
        reason=f"no fixed point within {max_iterations} iterations",
    )
