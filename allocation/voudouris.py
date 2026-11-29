"""
Direct implementation of the calculations in:

    Petros Voudouris, Per Stenstroem, Risat Pathan,
    "Federated Scheduling of Sporadic DAGs on Unrelated Multiprocessors",
    ACM TECS 20(5s), Article 87, September 2021.

Equation and definition numbers below refer to that paper. Everything in
this module is a pure function of (task, cluster, WCET model): nothing here
reserves processors, reads global state, or knows that edge servers exist.

Two things are very easy to get wrong and are called out explicitly:

  * Equation (6), the minimum capacity m_j, is a SUM OF SPEEDS. It is a
    fractional capacity in (0, P], not a processor count.

  * Corollary 2 recomputes W1, W_inf and m RELATIVE TO THE CLUSTER K_y.
    c_min is therefore the minimum over the cluster's processors only, not
    over the whole platform.

[PROJECT] Dummy source/sink vertices carry WCET 0 and are artificial: they
are not tasks in the sense of Voudouris (the paper requires 0 < c_x^{i,j}).
They are excluded from every count and every workload sum, and contribute 0
to path workloads. Only real computational vertices are considered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx

from model import Core, Node, Task
from model.wcet import DEFAULT_WCET_MODEL, WcetModel


# =====================================================================
# Per-vertex processor-dependent quantities
# =====================================================================

def vertex_wcet_on_processor(
    node: Node,
    core: Core,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] c_x^{i,j}: WCET of vertex i on processor x (Section 2).
    """
    return model.wcet(node, core)


def c_min(
    node: Node,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] c_min^{i,j} := min_{x in M} c_x^{i,j} (Section 2).

    [PAPER] Per Corollary 2 the minimum is taken over the cluster K_y when
    the DAG is analysed on a cluster, so ``cluster`` is the processor set to
    minimise over.
    """

    if not cluster:
        raise ValueError("cluster must contain at least one processor")

    return min(
        model.wcet(node, core)
        for core in cluster
    )


def speed(
    node: Node,
    core: Core,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] delta_x^{i,j} := c_min^{i,j} / c_x^{i,j} (Section 2).

    0 < delta <= 1, and a higher value means faster execution.
    """

    on_core = model.wcet(node, core)

    if on_core <= 0:
        raise ValueError(
            f"node {node.id} has non-positive WCET on core "
            f"{core.id}; the paper requires 0 < c_x^{{i,j}} < inf"
        )

    return c_min(node, cluster, model) / on_core


def speed_preference(
    node: Node,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> List[Tuple[float, int]]:
    """
    [PAPER] Definition 2.4: the sequence

        O^{i,j} = < O_1^{i,j}, ..., O_P^{i,j} >

    of NON-INCREASING speeds of the processors for vertex i.

    Returns (speed, core_id) pairs so that ProcIndex(O_s^{i,j}), used by
    Definition 5.1, is available alongside the speed itself.

    [PROJECT] Equal speeds are ordered by ascending core id. The paper does
    not fix a tie-break; a deterministic one is required for reproducible
    allocation.
    """

    ranked = [
        (
            speed(node, core, cluster, model),
            core.id,
        )
        for core in cluster
    ]

    ranked.sort(
        key=lambda item: (-item[0], item[1])
    )

    return ranked


# =====================================================================
# DAG workloads
# =====================================================================

def real_vertices(task: Task) -> List[Node]:
    """Real computational vertices, in deterministic id order."""

    return sorted(
        task.real_nodes(),
        key=lambda node: node.id,
    )


def total_workload(
    task: Task,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Definition 2.1 / Equation (1):

        W1^j := sum_i c_min^{i,j}

    the length of the sequential schedule under the best vertex-processor
    mapping.
    """

    return sum(
        c_min(node, cluster, model)
        for node in real_vertices(task)
    )


def critical_path_workload(
    task: Task,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Definition 2.2 / Equations (2) and (3):

        W_inf^j = W(cp_j),  cp_j = argmax_{gamma} W(gamma)

    where a path's workload sums c_min over its vertices.

    Note that this is NOT the same object as ``task.critical_path_length``:
    that one uses unit-speed WCETs, this one uses cluster-relative c_min. On
    a genuinely unrelated cluster the two can even select different paths,
    which is the point of Figure 1 in the paper.
    """

    weight: Dict[int, float] = {}

    for node in task.nodes.values():

        weight[node.id] = (
            0.0
            if node.is_dummy
            else c_min(node, cluster, model)
        )

    distance: Dict[int, float] = {}

    for node_id in nx.topological_sort(task.graph):

        incoming = [
            distance[p]
            for p in task.graph.predecessors(node_id)
        ]

        distance[node_id] = (
            (max(incoming) if incoming else 0.0)
            + weight[node_id]
        )

    return distance[task.sink_id]


def sequential_execution_time(
    task: Task,
    core: Core,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Section 2:

        S_x^j = sum_i c_x^{i,j}

    the length of the sequential execution of the whole DAG on processor x.
    """

    return sum(
        model.wcet(node, core)
        for node in real_vertices(task)
    )


def single_processor_utilization(
    task: Task,
    core: Core,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Definition 2.3 / Equation (4):

        U_x^j = S_x^j / T_j
    """

    return (
        sequential_execution_time(task, core, model)
        / task.period
    )


# =====================================================================
# Minimum capacity and makespan
# =====================================================================

def minimum_capacity(
    task: Task,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Definition 3.1 / Equation (6):

        m^j := sum_{x=1..P} ( min_{i=1..I_j} O_x^{i,j} )

    The inner minimum takes, for speed-preference rank x, the slowest such
    rank across all vertices of the DAG; the outer sum accumulates over the
    P ranks.

    This is a SUM OF SPEEDS, each in (0, 1], so 0 < m <= P. It is not a
    processor count. For a homogeneous cluster every speed is 1 and m = P,
    which collapses Equation (9) to Graham's classical bound, exactly as the
    paper notes after Corollary 1.
    """

    vertices = real_vertices(task)

    if not vertices:
        raise ValueError(
            f"task {task.id} has no real vertices"
        )

    if not cluster:
        raise ValueError("cluster must contain at least one processor")

    preferences = [
        [
            value
            for value, _core_id
            in speed_preference(node, cluster, model)
        ]
        for node in vertices
    ]

    return sum(
        min(
            preference[rank]
            for preference in preferences
        )
        for rank in range(len(cluster))
    )


def inflated_workload(
    task: Task,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Lemma 2 / Equation (7):

        w^j = (W1^j / m^j) * P
    """

    processors = len(cluster)

    return (
        total_workload(task, cluster, model)
        / minimum_capacity(task, cluster, model)
        * processors
    )


def inflated_pseudo_workload(
    task: Task,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Lemma 3 / Equation (8):

        wbar^j = ((P - 1) * W_inf^j / m^j) * P
    """

    processors = len(cluster)

    return (
        (processors - 1)
        * critical_path_workload(task, cluster, model)
        / minimum_capacity(task, cluster, model)
        * processors
    )


def makespan(
    task: Task,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Theorem 1 / Equation (9), in the cluster form of Corollary 2 /
    Equation (10):

        X_y^j <= ( W1_y^j + (P_y - 1) * W_inf,y^j ) / m_y^j

    where W1, W_inf and m are all computed with respect to the cluster K_y.

    For P_y = 1 this reduces to S_x^j, the sequential execution time on that
    processor, because c_min equals c_x and hence m = 1.
    """

    processors = len(cluster)

    return (
        (
            total_workload(task, cluster, model)
            + (processors - 1)
            * critical_path_workload(task, cluster, model)
        )
        / minimum_capacity(task, cluster, model)
    )


# =====================================================================
# Processor value
# =====================================================================

def processor_value(
    task: Task,
    core: Core,
    cluster: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Definitions 5.1-5.3 / Equations (11)-(13):

        b_{s,x,y}^{i,j} = true  iff  ProcIndex(O_{s,y}^{i,j}) = x
        cnt_{s,x,y}^{j} = sum_i b_{s,x,y}^{i,j}
        PV_{x,y}^{j}    = sum_{s=1..P_y} (1/s) * cnt_{s,x,y}^{j}

    That is: for every speed-preference rank s, count how many vertices of
    the DAG rank processor x at position s, and weight that count by 1/s so
    that being some vertex's fastest processor is worth more than being its
    tenth-fastest.

    PV is a preference/value score. It is deliberately NOT a utilization,
    NOT a raw speed, and NOT adjusted for resource contention: which
    processors are computationally valuable for this DAG is a separate
    question from what synchronization a given allocation induces, and the
    latter belongs to the later FIFO/LPP blocking analysis.
    """

    value = 0.0

    for node in real_vertices(task):

        for rank, (_speed, core_id) in enumerate(
            speed_preference(node, cluster, model),
            start=1,
        ):

            if core_id == core.id:
                value += 1.0 / rank
                break

    return value


def cluster_value(
    task: Task,
    cluster: Sequence[Core],
    reference: Optional[Sequence[Core]] = None,
    model: WcetModel = DEFAULT_WCET_MODEL,
) -> float:
    """
    [PAPER] Section 5.1:

        Phat_y^j = sum_{x in K_y} PV_{x,y}^j

    ``reference`` is the processor set the individual PV values are computed
    against.

    [PAPER AMBIGUITY] Definition 5.3 subscripts PV with the cluster K_y,
    which suggests recomputing PV against the temporary cluster. Algorithm 3
    however computes PV once, at line 4, against the whole ``Avail`` set and
    then only grows the cluster. Passing ``reference=Avail`` reproduces what
    Algorithm 3 literally does and is what FTSC below uses; passing
    ``reference=None`` recomputes against the cluster itself, matching the
    subscript in Definition 5.3. The two agree when the cluster is Avail.
    """

    basis = (
        list(cluster)
        if reference is None
        else list(reference)
    )

    return sum(
        processor_value(task, core, basis, model)
        for core in cluster
    )


# =====================================================================
# FTSC - Algorithm 3
# =====================================================================

@dataclass(frozen=True)
class FtscIteration:
    """One pass of the Algorithm 3 growth loop, kept for diagnostics."""

    num_processors: int
    core_ids: Tuple[int, ...]

    minimum_capacity: float
    total_workload: float
    critical_path_workload: float
    makespan: float

    schedulable: bool


@dataclass(frozen=True)
class FtscResult:
    """
    Return value of Algorithm 3: {ClusterProc, ClusterValue}.

    The paper returns ClusterValue = 0 on failure (Algorithm 3, lines
    12-13), which is reproduced here.
    """

    feasible: bool
    core_ids: Tuple[int, ...] = ()
    cluster_value: float = 0.0
    makespan: Optional[float] = None

    processor_values: Dict[int, float] = field(default_factory=dict)
    preference_order: Tuple[int, ...] = ()
    iterations: Tuple[FtscIteration, ...] = ()

    reason: str = ""


def ftsc(
    task: Task,
    available: Sequence[Core],
    model: WcetModel = DEFAULT_WCET_MODEL,
    include_full_set: bool = True,
    execution_deadline: Optional[float] = None,
) -> FtscResult:
    """
    [PAPER] Algorithm 3, FTSC(DAG G, Cluster Avail).

        4  Pref = sort Avail by PV_{x,Avail}^j
        5  for p = 1; p < |Avail|; p++
        6      s = first p processors of Pref
        7      if X_s^G / D^G <= 1 and Phat_s^G <= ClusterValue
        8          ClusterValue = Phat_s^G
        9          ClusterProc  = s
        10         break

    Because line 10 breaks on the first success and ClusterValue starts at
    MAX_FLOAT, the second conjunct of line 7 is always true when reached.
    The effective behaviour is: grow the cluster in processor-value order
    and stop at the first cluster that meets the deadline.

    [INTEGRATION ASSUMPTION] ``available`` must contain processors of a
    single server. FTSC never sees the whole platform in this project; see
    model/server.py for why.

    [PAPER DEVIATION] ``include_full_set`` defaults to True, so p ranges
    over 1..|Avail| inclusive. Algorithm 3 line 5 as printed uses
    ``p < |Avail|``, which never evaluates the full available set and would
    reject a DAG that needs every free processor. That reads as an
    off-by-one in the pseudocode rather than an intended restriction. Set
    the flag to False to reproduce the printed loop exactly.
    """

    if not available:
        return FtscResult(
            feasible=False,
            reason="no available processors on this server",
        )

    servers = {core.server_id for core in available}

    if len(servers) > 1:
        raise ValueError(
            "FTSC received processors from more than one server "
            f"({sorted(servers, key=lambda s: (s is not None, s))}); "
            "a federated cluster must stay inside one execution domain"
        )

    basis = list(available)

    values = {
        core.id: processor_value(task, core, basis, model)
        for core in basis
    }

    # Higher processor value first; ascending core id breaks ties so the
    # allocation is reproducible.
    preference = sorted(
        basis,
        key=lambda core: (-values[core.id], core.id),
    )

    limit = (
        len(preference)
        if include_full_set
        else len(preference) - 1
    )

    iterations: List[FtscIteration] = []

    for size in range(1, limit + 1):

        temporary = preference[:size]

        capacity = minimum_capacity(task, temporary, model)
        work = total_workload(task, temporary, model)
        span = critical_path_workload(task, temporary, model)

        bound = (
            work
            + (size - 1) * span
        ) / capacity

        budget = task.deadline if execution_deadline is None else execution_deadline
        schedulable = bound <= budget

        iterations.append(
            FtscIteration(
                num_processors=size,
                core_ids=tuple(
                    core.id for core in temporary
                ),
                minimum_capacity=capacity,
                total_workload=work,
                critical_path_workload=span,
                makespan=bound,
                schedulable=schedulable,
            )
        )

        if schedulable:

            return FtscResult(
                feasible=True,
                core_ids=tuple(
                    core.id for core in temporary
                ),
                cluster_value=sum(
                    values[core.id]
                    for core in temporary
                ),
                makespan=bound,
                processor_values=dict(values),
                preference_order=tuple(
                    core.id for core in preference
                ),
                iterations=tuple(iterations),
            )

    return FtscResult(
        feasible=False,
        cluster_value=0.0,
        processor_values=dict(values),
        preference_order=tuple(
            core.id for core in preference
        ),
        iterations=tuple(iterations),
        reason=(
            f"no cluster of up to {limit} processor(s) meets "
            f"D={task.deadline:g}"
        ),
    )
