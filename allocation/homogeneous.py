"""
Federated core sizing on IDENTICAL processors.

This is the DEFAULT allocation path. It replaces PV/FTSC for the current
platform, where every core inside a server has the same speed and no
per-vertex processor preference exists to exploit.

=====================================================================
THE BOUND, AND WHERE IT COMES FROM
=====================================================================

[PAPER] Dinh et al., "Blocking Analysis for Spin Locks in Real-Time
Parallel Tasks", Section 2 (Model and Background), Lemma 1:

    "Given a high-utilization, implicit deadline, parallel task (u_i > 1)
     with work C_i, critical-path length L_i and deadline D_i,

         n_i = ceil( (C_i - L_i) / (D_i - L_i) )

     dedicated cores are sufficient to guarantee that all jobs of this task
     will meet their deadlines, when scheduled with a greedy scheduler."

Dinh attributes the lemma to Li et al. (their reference [7]), the original
federated-scheduling result.

[PAPER] Jiang et al., "Scheduling and Analysis of Parallel Real-Time Tasks
with Semaphores" (LPP), Section 5, independently uses the same quantity:

    "Initially, we set m_i = ceil( (C_i - L_i)/(D_i - L_i) ) for each tau_i,
     which is the number of processors to make tau_i schedulable without
     considering the shared resources."

That is precisely our situation: a no-lock allocation, which the later
FIFO/LPP layer will inflate.

[PAPER] Voudouris et al., Equation (9), specialized to identical
processors, gives the same thing. With every speed equal to 1 the minimum
capacity of Equation (6) is m = P, so

    X = (W1 + (P-1) * W_inf) / P
      = C/P + L - L/P
      = L + (C - L) / P

which is Graham's classical bound - exactly as Voudouris notes after
Corollary 1. Setting X <= D and solving for P reproduces the lemma above.

So all three supplied federated papers agree on this bound. It is not a new
formula, and the legacy allocator in this repository already used it.

=====================================================================
VARIABLES
=====================================================================

    C_i(s)  work: sum of the DAG's vertex execution times on a processor of
            speed s. Server-specific.
    L_i(s)  critical-path length (span): longest weighted source-to-sink
            path, weighted by execution time on a processor of speed s.
            Server-specific - the span scales with speed too, it is not a
            fixed reference value.
    D_i     relative deadline. Implicit deadlines, so D_i = T_i.
    m_i     number of DEDICATED, IDENTICAL processors given to the task.

The response-time bound realized by m processors is

    R_i(m) = L_i + (C_i - L_i) / m

which is decreasing in m and tends to L_i. Hence no m can help when
L_i >= D_i: the critical path alone already misses the deadline.

=====================================================================
ASSUMPTIONS THE BOUND CARRIES
=====================================================================

  * IDENTICAL processors. This is why the module refuses a non-uniform
    server rather than silently averaging speeds.
  * DEDICATED processors: the cluster is exclusive to one DAG, with no
    interference from other tasks.
  * GREEDY / WORK-CONSERVING execution inside the cluster: no processor of
    the cluster may idle while a vertex of that DAG is ready. The runtime
    must honour this or the bound does not hold.
  * Implicit deadlines, sporadic (periodic is a special case) releases.
  * u_i > 1 in Dinh's statement. In this project that precondition is
    automatic: the sequential path is tried first, so the federated path is
    only reached when the DAG does NOT fit on one processor, i.e. u_i(s) > 1
    - and then the formula necessarily yields m >= 2.
  * NO resource sharing. Blocking is explicitly outside this bound; both
    Dinh and Jiang add it on top later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from model import Core, Task
from model.wcet import DEFAULT_WCET_MODEL, WcetModel

from .voudouris import (
    critical_path_workload,
    sequential_execution_time,
)


# =====================================================================
# Server-scaled workload
# =====================================================================

def scaled_work(
    task: Task,
    core: Core,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    C_i(s): total work on a processor of this server.

    Derived through the WCET abstraction rather than by dividing a reference
    C by a speed, so a genuinely unrelated platform stays expressible.
    Reuses Voudouris Definition 2.3's S_x, which is the same sum.
    """

    return sequential_execution_time(task, core, model)


def scaled_span(
    task: Task,
    core: Core,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    L_i(s): critical-path length on a processor of this server.

    The span is NOT speed-invariant: it scales with processor speed just as
    the work does. On a uniform cluster this equals L_reference / s, but it
    is computed from the scaled vertex times rather than assumed.
    """

    return critical_path_workload(task, [core], model)


def utilization(
    task: Task,
    core: Core,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """U_i(s) = C_i(s) / T_i."""

    return scaled_work(task, core, model) / task.period


# =====================================================================
# The bound
# =====================================================================

def response_bound(
    work: float,
    span: float,
    processors: int,
) -> float:
    """
    [PAPER] R_i(m) = L_i + (C_i - L_i) / m

    Graham's bound for a greedy scheduler on m identical dedicated
    processors; equivalently Voudouris Equation (9) with all speeds equal.
    """

    if processors < 1:
        raise ValueError("processors must be >= 1")

    return span + (work - span) / processors


def required_cores(
    work: float,
    span: float,
    deadline: float,
) -> Optional[int]:
    """
    [PAPER] Dinh et al. Lemma 1 / Jiang et al. Section 5:

        m_i = ceil( (C_i - L_i) / (D_i - L_i) )

    Returns None when no number of processors can help, which happens
    exactly when L_i >= D_i: the critical path is a lower bound on the
    response time regardless of how many processors are supplied.

    The result is clamped at 1 so that a DAG whose work already fits within
    its deadline reports one processor rather than zero.
    """

    if span >= deadline:
        return None

    return max(
        1,
        math.ceil(
            (work - span)
            / (deadline - span)
        ),
    )


# =====================================================================
# Cluster sizing on one server
# =====================================================================

@dataclass(frozen=True)
class SizingStep:
    """R_i(m) for one candidate m, kept for diagnostics."""

    num_processors: int
    bound: float
    schedulable: bool


@dataclass(frozen=True)
class ClusterSizing:
    """Outcome of sizing a dedicated cluster on one uniform server."""

    feasible: bool

    num_processors: int = 0
    core_ids: Tuple[int, ...] = ()

    work: float = 0.0
    span: float = 0.0
    bound: Optional[float] = None

    required: Optional[int] = None
    available: int = 0

    steps: Tuple[SizingStep, ...] = ()
    reason: str = ""


def size_federated_cluster(
    task: Task,
    available_cores: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
    max_steps: int = 16,
    execution_deadline: Optional[float] = None,
) -> ClusterSizing:
    """
    Size a dedicated cluster for one DAG on one internally uniform server.

    Because the processors are identical, WHICH of them to take carries no
    information: the cluster is taken in ascending core id. No processor
    value, no speed-preference ordering, no ranking among equivalent cores.

    ``available_cores`` must all belong to one server and share one speed.
    """

    if not available_cores:
        return ClusterSizing(
            feasible=False,
            reason="no processor is free for an exclusive cluster",
        )

    servers = {core.server_id for core in available_cores}

    if len(servers) > 1:
        raise ValueError(
            "cluster sizing received processors from more than one server "
            f"({sorted(servers, key=lambda s: (s is not None, s))}); "
            "a federated cluster must stay inside one execution domain"
        )

    speeds = {core.speed for core in available_cores}

    if len(speeds) > 1:
        raise ValueError(
            f"cluster sizing requires identical processors, got speeds "
            f"{sorted(speeds)}; use the unrelated PV/FTSC strategy instead"
        )

    ordered = sorted(available_cores, key=lambda core: core.id)
    reference = ordered[0]

    work = scaled_work(task, reference, model)
    span = scaled_span(task, reference, model)

    budget = task.deadline if execution_deadline is None else execution_deadline
    needed = required_cores(work, span, budget)

    # Diagnostic ladder: R_i(m) for the first few m.
    steps = tuple(
        SizingStep(
            num_processors=size,
            bound=response_bound(work, span, size),
            schedulable=(
                response_bound(work, span, size) <= budget
            ),
        )
        for size in range(
            1,
            min(len(ordered), max_steps) + 1,
        )
    )

    if needed is None:
        return ClusterSizing(
            feasible=False,
            work=work,
            span=span,
            available=len(ordered),
            steps=steps,
            reason=(
                f"critical path L={span:.3f} >= D={budget:g} (execution budget); "
                "no number of processors can meet the deadline"
            ),
        )

    if needed > len(ordered):
        return ClusterSizing(
            feasible=False,
            work=work,
            span=span,
            required=needed,
            available=len(ordered),
            steps=steps,
            reason=(
                f"needs {needed} dedicated processors, only "
                f"{len(ordered)} free on this server"
            ),
        )

    chosen = ordered[:needed]

    return ClusterSizing(
        feasible=True,
        num_processors=needed,
        core_ids=tuple(core.id for core in chosen),
        work=work,
        span=span,
        bound=response_bound(work, span, needed),
        required=needed,
        available=len(ordered),
        steps=steps,
    )
