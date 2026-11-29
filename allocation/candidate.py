"""
Per-task / per-server candidate evaluation.

For one DAG task and one execution domain this answers:

    can this whole task run inside this server, and at what predicted cost?

[INTEGRATION ASSUMPTION] Evaluating several servers as alternative
execution domains is this project's offloading layer. Everything INSIDE one
server is Voudouris: single-processor EDF (Condition 2.1) first, otherwise
PV + FTSC (Algorithm 3).

Evaluation is PURE. It reads platform state and never mutates it, so all
servers can be compared before anything is committed. Reservation happens
only when a plan is frozen, which is Phase 6 and not this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Sequence, Tuple

from model import Core, Task
from model.server import Server
from model.wcet import DEFAULT_WCET_MODEL, WcetModel

from .homogeneous import (
    ClusterSizing,
    scaled_span,
    scaled_work,
    size_federated_cluster,
)
from .offload import NoOffloadCost, OffloadModel
from .voudouris import (
    FtscResult,
    ftsc,
    sequential_execution_time,
    single_processor_utilization,
)


EPS = 1e-9


class SequentialCorePolicy(str, Enum):
    """
    Which processor a sequential DAG takes, when several pass Condition 2.1.

    PAPER_FIRST_FIT
        [PAPER] Algorithm 2, line 5: "find the FIRST cluster index that
        P_c = 1 and the single processor schedulability test is true", i.e.
        pack onto partitions already in use before opening a fresh
        processor, in index order.

        This is the DEFAULT and the reference policy. It is what the paper
        does, and it conserves free processors for later federated clusters.

    FASTEST
        [PROJECT] Smallest S_x^j, then already-used partitions, then core id.

        A named project policy, available for comparison, deliberately NOT
        canonical. Its motivation is that the candidate's predicted bound is
        used to compare execution domains, so a needlessly slow processor
        understates a server; its cost is that it opens fresh processors
        that a later federated cluster may need.

    Note that under the Phase 6 restructuring this choice narrows: opening a
    FRESH single-processor cluster is FTSC's job (Algorithm 2 lines 10-14),
    and FTSC already orders by processor value. This policy then governs
    only the join-an-existing-partition step of line 5.
    """

    PAPER_FIRST_FIT = "paper_first_fit"
    FASTEST = "fastest"


class AllocationStrategy(str, Enum):
    """
    How the federated path sizes and selects a cluster inside a server.

    HOMOGENEOUS
        [PAPER] Dinh Lemma 1 / Jiang Section 5 / Voudouris Eq. (9)
        specialized to identical processors:

            m_i = ceil( (C_i(s) - L_i(s)) / (D_i - L_i(s)) )

        The DEFAULT. Requires an internally uniform server, which is what
        the generator produces. Since the processors are interchangeable,
        the cluster is taken in ascending core id and no ranking is needed.

    UNRELATED_PV_FTSC
        [PAPER] Voudouris Definition 5.3 + Algorithm 3.

        An OPTIONAL extension for a genuinely unrelated server, where
        c[v, p] differs per vertex and processor so that different vertices
        prefer different processors. It solves a strictly harder
        processor-selection problem than the current platform poses; on a
        uniform server it adds ProcIndex tie semantics and a ranking among
        equivalent cores without adding information.

        Retained, tested and isolated, but not the primary experiment.
    """

    HOMOGENEOUS = "homogeneous"
    UNRELATED_PV_FTSC = "unrelated_pv_ftsc"


class ExecutionMode(str, Enum):
    """
    How a task ends up executing, once a server has been chosen.

    [PAPER] Voudouris, Section 5: a DAG either receives a dedicated subset
    of processors, or executes sequentially on a single processor as in
    partitioned scheduling.

    This is a property of a (task, server) PAIR, never of a task alone. The
    same DAG may need a federated cluster locally and fit on one processor
    of a faster edge server, which is precisely why the old global
    heavy/light classification had to go.
    """

    SEQUENTIAL = "sequential"
    FEDERATED = "federated"


@dataclass
class PlatformState:
    """
    Which processors are already committed, and how.

    A processor is either
      * reserved exclusively for one federated cluster, or
      * available as a P-EDF partition for sequential tasks,
    never both.
    """

    reserved: Dict[int, int] = field(default_factory=dict)
    edf_load: Dict[int, float] = field(default_factory=dict)
    edf_tasks: Dict[int, List[int]] = field(default_factory=dict)

    def is_reserved(self, core_id: int) -> bool:
        return core_id in self.reserved

    def load_of(self, core_id: int) -> float:
        return self.edf_load.get(core_id, 0.0)

    def hosts_sequential_tasks(self, core_id: int) -> bool:
        return bool(self.edf_tasks.get(core_id))

    def available_cores(
        self,
        server: Server,
    ) -> List[Core]:
        """Processors of this server not held by a federated cluster."""

        return [
            core
            for core in server.cores
            if not self.is_reserved(core.id)
        ]

    def unused_cores(
        self,
        server: Server,
    ) -> List[Core]:
        """
        Processors of this server that are neither reserved nor already an
        active P-EDF partition.

        A federated cluster needs these: it cannot share a processor with
        ordinary sequential tasks.
        """

        return [
            core
            for core in self.available_cores(server)
            if not self.hosts_sequential_tasks(core.id)
        ]

    # -- commitment; used by the allocator, never by evaluation ---------

    def reserve_cluster(
        self,
        task_id: int,
        core_ids: Sequence[int],
    ) -> None:

        for core_id in core_ids:

            if self.is_reserved(core_id):
                raise ValueError(
                    f"core {core_id} is already reserved for task "
                    f"{self.reserved[core_id]}"
                )

            if self.hosts_sequential_tasks(core_id):
                raise ValueError(
                    f"core {core_id} hosts sequential tasks and cannot "
                    "join an exclusive federated cluster"
                )

            self.reserved[core_id] = task_id

    def add_sequential(
        self,
        task_id: int,
        core_id: int,
        utilization: float,
    ) -> None:

        if self.is_reserved(core_id):
            raise ValueError(
                f"core {core_id} is reserved for federated task "
                f"{self.reserved[core_id]}"
            )

        self.edf_load[core_id] = (
            self.load_of(core_id) + utilization
        )

        self.edf_tasks.setdefault(
            core_id,
            [],
        ).append(task_id)

    def copy(self) -> "PlatformState":

        return PlatformState(
            reserved=dict(self.reserved),
            edf_load=dict(self.edf_load),
            edf_tasks={
                core_id: list(task_ids)
                for core_id, task_ids in self.edf_tasks.items()
            },
        )


@dataclass(frozen=True)
class SequentialOption:
    """One processor of this server that could host the DAG sequentially."""

    core_id: int
    sequential_time: float
    utilization: float
    existing_load: float
    resulting_load: float
    feasible: bool
    hosts_other_tasks: bool


@dataclass(frozen=True)
class CandidateAllocation:
    """
    The result of evaluating one task against one server.

    ``predicted_compute_bound`` is an OFFLINE analytical quantity:
      * SEQUENTIAL: S_x^j, the DAG's own sequential length on that
        processor. The deadline guarantee comes from the EDF utilization
        test, not from this number, so a shared partition may well complete
        later than S_x^j.
      * FEDERATED: the Corollary 2 makespan bound of the chosen cluster.

    Neither is an observed response time. Runtime completion must be
    measured from simulation events, never substituted with this bound.
    """

    task_id: int
    server_id: Optional[int]
    server_name: str

    feasible: bool
    execution_mode: Optional[ExecutionMode] = None
    core_ids: Tuple[int, ...] = ()

    predicted_compute_bound: Optional[float] = None
    offload_delay: float = 0.0
    predicted_end_to_end_bound: Optional[float] = None

    scaled_work: Optional[float] = None
    scaled_critical_path: Optional[float] = None

    cluster_value: float = 0.0
    rejection_reason: str = ""

    sequential_options: Tuple[SequentialOption, ...] = ()
    sizing: Optional[ClusterSizing] = None
    ftsc_result: Optional[FtscResult] = None

    @property
    def num_processors(self) -> int:
        return len(self.core_ids)


def evaluate_task_on_server(
    task: Task,
    server: Server,
    state: PlatformState,
    model: WcetModel = DEFAULT_WCET_MODEL,
    offload: Optional[OffloadModel] = None,
    include_full_set: bool = True,
    sequential_policy: SequentialCorePolicy = SequentialCorePolicy.PAPER_FIRST_FIT,
    strategy: AllocationStrategy = AllocationStrategy.HOMOGENEOUS,
) -> CandidateAllocation:
    """
    Evaluate one whole DAG against one execution domain.

    A. Scale the DAG's work and critical path to this server's processors.

    B. [PAPER] Condition 2.1: can the DAG execute sequentially on one
       processor without pushing that P-EDF partition's utilization above
       one?

    C. Otherwise size a dedicated cluster:
         HOMOGENEOUS       [PAPER] Dinh Lemma 1, m = ceil((C-L)/(D-L))
         UNRELATED_PV_FTSC [PAPER] Voudouris Algorithm 3

    D. Add the task-level offload delay (0 for local), kept SEPARATE from
       the compute bound - offload delay is transfer time, not CPU work, and
       must never inflate C or L.

    Pure: ``state`` is not modified, no processor is reserved.
    """

    offload = offload or NoOffloadCost()

    delay = offload.delay(task, server)
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("offload delay must be finite and nonnegative")
    execution_budget = task.deadline - delay

    def reject(reason: str) -> CandidateAllocation:
        return CandidateAllocation(
            task_id=task.id,
            server_id=server.id,
            server_name=server.name,
            feasible=False,
            offload_delay=delay,
            rejection_reason=reason,
        )

    if execution_budget <= 0:
        return reject("offload delay leaves no execution budget before deadline")

    available = state.available_cores(server)

    if not available:
        return reject(
            "every processor of this server is reserved for a "
            "federated cluster"
        )

    # Server-scaled workload. Both C and L depend on processor speed.
    reference = min(available, key=lambda core: core.id)
    server_work = scaled_work(task, reference, model)
    server_span = scaled_span(task, reference, model)

    # -----------------------------------------------------------------
    # A. Sequential / P-EDF path
    # -----------------------------------------------------------------

    options: List[SequentialOption] = []

    for core in available:

        utilization = single_processor_utilization(
            task,
            core,
            model,
        )

        existing = state.load_of(core.id)
        resulting = existing + utilization

        options.append(
            SequentialOption(
                core_id=core.id,
                sequential_time=sequential_execution_time(
                    task,
                    core,
                    model,
                ),
                utilization=utilization,
                existing_load=existing,
                resulting_load=resulting,
                feasible=resulting <= 1.0 + EPS,
                hosts_other_tasks=state.hosts_sequential_tasks(
                    core.id
                ),
            )
        )

    feasible_options = [
        option
        for option in options
        if option.feasible and option.sequential_time <= execution_budget + EPS
    ]

    if feasible_options:

        if sequential_policy is SequentialCorePolicy.PAPER_FIRST_FIT:
            def order(option: SequentialOption):
                return (
                    0 if option.hosts_other_tasks else 1,
                    option.core_id,
                )
        else:
            def order(option: SequentialOption):
                return (
                    option.sequential_time,
                    0 if option.hosts_other_tasks else 1,
                    option.core_id,
                )

        chosen = min(feasible_options, key=order)

        return CandidateAllocation(
            task_id=task.id,
            server_id=server.id,
            server_name=server.name,
            feasible=True,
            execution_mode=ExecutionMode.SEQUENTIAL,
            core_ids=(chosen.core_id,),
            predicted_compute_bound=chosen.sequential_time,
            offload_delay=delay,
            predicted_end_to_end_bound=(
                chosen.sequential_time + delay
            ),
            scaled_work=server_work,
            scaled_critical_path=server_span,
            cluster_value=0.0,
            sequential_options=tuple(options),
        )

    # -----------------------------------------------------------------
    # B. Federated path
    # -----------------------------------------------------------------

    exclusive = state.unused_cores(server)

    if not exclusive:
        return CandidateAllocation(
            task_id=task.id,
            server_id=server.id,
            server_name=server.name,
            feasible=False,
            offload_delay=delay,
            rejection_reason=(
                "no single processor can host the DAG sequentially and "
                "no processor is free for an exclusive cluster"
            ),
            sequential_options=tuple(options),
            scaled_work=server_work,
            scaled_critical_path=server_span,
        )

    if strategy is AllocationStrategy.HOMOGENEOUS:

        sizing = size_federated_cluster(
            task, exclusive, model=model, execution_deadline=execution_budget
        )

        if not sizing.feasible:
            return CandidateAllocation(
                task_id=task.id,
                server_id=server.id,
                server_name=server.name,
                feasible=False,
                offload_delay=delay,
                rejection_reason=sizing.reason,
                sequential_options=tuple(options),
                scaled_work=server_work,
                scaled_critical_path=server_span,
                sizing=sizing,
            )

        return CandidateAllocation(
            task_id=task.id,
            server_id=server.id,
            server_name=server.name,
            feasible=True,
            execution_mode=ExecutionMode.FEDERATED,
            core_ids=sizing.core_ids,
            predicted_compute_bound=sizing.bound,
            offload_delay=delay,
            predicted_end_to_end_bound=sizing.bound + delay,
            scaled_work=server_work,
            scaled_critical_path=server_span,
            sequential_options=tuple(options),
            sizing=sizing,
        )

    # Optional unrelated-platform strategy.
    result = ftsc(
        task,
        exclusive,
        model=model,
        include_full_set=include_full_set,
        execution_deadline=execution_budget,
    )

    if not result.feasible or result.makespan > execution_budget + EPS:
        return CandidateAllocation(
            task_id=task.id,
            server_id=server.id,
            server_name=server.name,
            feasible=False,
            offload_delay=delay,
            rejection_reason=result.reason or "compute bound plus transfer exceeds deadline",
            sequential_options=tuple(options),
            scaled_work=server_work,
            scaled_critical_path=server_span,
            ftsc_result=result,
        )

    return CandidateAllocation(
        task_id=task.id,
        server_id=server.id,
        server_name=server.name,
        feasible=True,
        execution_mode=ExecutionMode.FEDERATED,
        core_ids=result.core_ids,
        predicted_compute_bound=result.makespan,
        offload_delay=delay,
        predicted_end_to_end_bound=(
            result.makespan + delay
        ),
        scaled_work=server_work,
        scaled_critical_path=server_span,
        cluster_value=result.cluster_value,
        sequential_options=tuple(options),
        ftsc_result=result,
    )


def evaluate_task_on_all_servers(
    task: Task,
    servers: Sequence[Server],
    state: PlatformState,
    model: WcetModel = DEFAULT_WCET_MODEL,
    offload: Optional[OffloadModel] = None,
    include_full_set: bool = True,
    sequential_policy: SequentialCorePolicy = SequentialCorePolicy.PAPER_FIRST_FIT,
    strategy: AllocationStrategy = AllocationStrategy.HOMOGENEOUS,
) -> List[CandidateAllocation]:
    """Evaluate one task against every execution domain, in server order."""

    return [
        evaluate_task_on_server(
            task,
            server,
            state,
            model=model,
            offload=offload,
            include_full_set=include_full_set,
            sequential_policy=sequential_policy,
            strategy=strategy,
        )
        for server in servers
    ]


def select_candidate(
    candidates: Sequence[CandidateAllocation],
) -> Optional[CandidateAllocation]:
    """
    Default whole-task server selection policy.

    1. discard infeasible candidates;
    2. smallest predicted end-to-end bound
       (compute bound + task-level offload delay);
    3. tie-break: fewer dedicated processors, then deterministic server
       order (local before edge, then ascending server id).

    No local bias, no edge bias, no resource-contention term, no balancing
    bonus. Kept as a separate function so the policy can be swapped.
    """

    feasible = [
        candidate
        for candidate in candidates
        if candidate.feasible
    ]

    if not feasible:
        return None

    def order(candidate: CandidateAllocation):
        return (
            candidate.predicted_end_to_end_bound,
            candidate.num_processors,
            candidate.server_id is not None,
            -1 if candidate.server_id is None else candidate.server_id,
        )

    return min(feasible, key=order)
