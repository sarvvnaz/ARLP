"""
Dinh et al. FIFO spin-lock blocking analysis.

The centrepiece is the paper's own worked example (Section 6.1, Figs. 2-4):
two tasks, each with two unit-length requests to one FIFO-ordered resource.
The paper states n1 = n2 = 2, BC1 <= 5, BL1 <= 4, and an updated n'1 = 6.
Reproducing those four numbers exercises Lemmas 3-6 and Theorems 11-12
together.
"""

from __future__ import annotations

import pytest

from analysis import (
    critical_path_blocking,
    fifo_fixed_point,
    inter_task_cp_blocking,
    inter_task_work_blocking,
    intra_task_cp_blocking,
    intra_task_work_blocking,
    max_critical_section,
    njobs,
    request_count,
    required_cores_with_blocking,
    work_blocking,
)
from model import Segment, Task
from tests.helpers import parallel_task


def two_request_task(task_id: int, period: float = 10.0) -> Task:
    """
    The paper's Fig. 2 task: 14 unit nodes, critical-path length 4, two
    unit-length requests to resource 1, implicit deadline D = T = 10.

    Structure: a 4-node chain in parallel with 10 independent nodes, so
    C = 14 and L = 4. Two of the independent nodes are entirely one
    critical section, giving R = 2 and F = 1.
    """

    import networkx as nx
    from model import Node

    chain_len, wide = 4, 10
    sink_id = chain_len + wide + 1

    graph = nx.DiGraph()
    graph.add_nodes_from(range(sink_id + 1))

    # source -> 1 -> 2 -> 3 -> 4 -> sink   (the critical path)
    graph.add_edge(0, 1)
    for index in range(1, chain_len):
        graph.add_edge(index, index + 1)
    graph.add_edge(chain_len, sink_id)

    # source -> each wide node -> sink
    for index in range(chain_len + 1, chain_len + wide + 1):
        graph.add_edge(0, index)
        graph.add_edge(index, sink_id)

    nodes = {
        0: Node(id=0, wcet=0.0, is_dummy=True),
        sink_id: Node(id=sink_id, wcet=0.0, is_dummy=True),
    }

    for index in range(1, chain_len + wide + 1):
        # Two of the wide nodes are pure critical sections.
        critical = index in (chain_len + 1, chain_len + 2)
        nodes[index] = Node(
            id=index,
            wcet=1.0,
            segments=[
                Segment(1.0, resource_id=1)
                if critical
                else Segment(1.0)
            ],
        )

    for u, v in graph.edges:
        graph.edges[u, v]["comm"] = 0.0

    task = Task(
        id=task_id,
        period=period,
        graph=graph,
        nodes=nodes,
        source_id=0,
        sink_id=sink_id,
    )

    assert task.wcet == 14.0
    assert task.critical_path_length == 4.0

    return task


# =====================================================================
# Task-level quantities
# =====================================================================

def test_request_count_and_max_critical_section():
    task = two_request_task(1)

    assert request_count(task, 1) == 2
    assert max_critical_section(task, 1) == 1.0
    assert request_count(task, 2) == 0
    assert max_critical_section(task, 2) == 0.0


def test_njobs_matches_the_paper_formula():
    """njobs(t_j, t) = ceil((t + r_j)/T_j), with r_j = D_j by default."""

    task = two_request_task(2, period=10.0)

    assert njobs(task, 10.0) == 2          # ceil((10 + 10)/10)
    assert njobs(task, 0.0) == 1           # ceil(10/10)
    assert njobs(task, 25.0) == 4          # ceil(35/10)
    assert njobs(task, 10.0, response_time=5.0) == 2   # ceil(15/10)


# =====================================================================
# Lemma 3 / Lemma 4: intra-task
# =====================================================================

def test_intra_task_work_blocking_lemma_3():
    """R=2, n=2, F=1 -> 2*1/2 + 1*0 = 1."""

    assert intra_task_work_blocking(2, 2, 1.0) == pytest.approx(1.0)


def test_intra_task_work_blocking_when_requests_exceed_cores():
    """
    R=5, n=3, F=2:
        min(5,3)*(min(5,3)-1)/2 = 3*2/2 = 3
        (n-1)*max(R-n,0)        = 2*2   = 4
        total 7, times F=2      = 14
    """

    assert intra_task_work_blocking(5, 3, 2.0) == pytest.approx(14.0)


def test_intra_task_work_blocking_is_zero_on_one_core():
    """A single core cannot block itself: no two requests are concurrent."""

    assert intra_task_work_blocking(9, 1, 3.0) == 0.0


def test_intra_task_cp_blocking_lemma_4():
    """min{(n-1)*Y, R-Y} * F."""

    # n=2, R=2, F=1: Y=1 -> min(1, 1) = 1;  Y=2 -> min(2, 0) = 0.
    assert intra_task_cp_blocking(1, 2, 2, 1.0) == pytest.approx(1.0)
    assert intra_task_cp_blocking(2, 2, 2, 1.0) == pytest.approx(0.0)


# =====================================================================
# Lemma 5 / Lemma 6: inter-task, FIFO
# =====================================================================

def test_inter_task_work_blocking_lemma_5():
    """min{R_iq * n_j, njobs * R_jq * n_i} * F_jq."""

    # R_iq=2, n_j=2, njobs=2, R_jq=2, n_i=2, F=1 -> min(4, 8) = 4.
    assert inter_task_work_blocking(2, 2, 2, 2, 2, 1.0) == pytest.approx(4.0)

    # Interference-limited branch: njobs=1 -> min(4, 2) = 2.
    assert inter_task_work_blocking(2, 2, 2, 1, 1, 1.0) == pytest.approx(2.0)


def test_inter_task_cp_blocking_lemma_6():
    """min{n_j * Y, njobs * R_jq} * F_jq."""

    assert inter_task_cp_blocking(1, 2, 2, 2, 1.0) == pytest.approx(2.0)
    assert inter_task_cp_blocking(2, 2, 2, 2, 1.0) == pytest.approx(4.0)
    # njobs-limited: min(2*2, 1*2) = 2.
    assert inter_task_cp_blocking(2, 2, 2, 1, 1.0) == pytest.approx(2.0)


# =====================================================================
# The paper's worked example, Section 6.1
# =====================================================================

@pytest.fixture
def paper_example():
    t1 = two_request_task(1)
    t2 = two_request_task(2)
    return [t1, t2]


def test_paper_example_work_blocking_is_five(paper_example):
    """
    [PAPER] "For n1 = 2, we can apply Theorem 11 and get BC1 <= 5."

        intra:  min(2,2)*1/2 = 1
        inter:  min(R_1q*n_2, njobs*R_2q*n_1) * F = min(2*2, 2*2*2) = 4
        BC1 = 1 + 4 = 5
    """

    t1, t2 = paper_example
    cores = {1: 2, 2: 2}

    total, breakdown = work_blocking(t1, cores, [t1, t2])

    assert total == pytest.approx(5.0)
    assert breakdown[1] == pytest.approx(5.0)


def test_paper_example_critical_path_blocking_is_four(paper_example):
    """
    [PAPER] "we can apply Theorem 12 to calculate BL1 <= 4."

        Y=1: intra min(1*1, 2-1)=1 ; inter min(2*1, 2*2)=2 -> 3
        Y=2: intra min(1*2, 2-2)=0 ; inter min(2*2, 2*2)=4 -> 4   <- max
    """

    t1, t2 = paper_example
    cores = {1: 2, 2: 2}

    total, breakdown = critical_path_blocking(t1, cores, [t1, t2])

    assert total == pytest.approx(4.0)
    assert breakdown[1] == pytest.approx(4.0)


def test_paper_example_updated_core_count_is_six(paper_example):
    """
    [PAPER] "The updated number of cores allocated to t1,
             n'1 = (14 + 5 - 4 - 4) / (10 - 4 - 4) = 6"

    C1 = 14, BC1 = 5, L1 = 4, BL1 = 4, D1 = 10 -> ceil(11/2) = 6.
    """

    updated = required_cores_with_blocking(
        work=14.0,
        span=4.0,
        deadline=10.0,
        work_blocking_time=5.0,
        path_blocking_time=4.0,
    )

    assert updated == 6


def test_no_blocking_reduces_to_lemma_1():
    """With BC = BL = 0, Equation (1) is Lemma 1."""

    from allocation import required_cores

    for work, span, deadline in [
        (200.0, 20.0, 100.0),
        (240.0, 30.0, 100.0),
        (14.0, 4.0, 10.0),
    ]:
        assert required_cores_with_blocking(
            work, span, deadline, 0.0, 0.0
        ) == required_cores(work, span, deadline)


def test_inflated_critical_path_can_make_a_task_infeasible():
    assert required_cores_with_blocking(
        work=100.0, span=40.0, deadline=50.0,
        work_blocking_time=0.0, path_blocking_time=15.0,
    ) is None


# =====================================================================
# Algorithm 1: the fixed point
# =====================================================================

def test_fixed_point_converges_when_there_is_slack():
    """
    Same tasks, but D = 40 instead of 10, so D - L - BL is large.

    BC1 = 5, BL1 = 4 -> n'1 = ceil((14 + 5 - 4 - 4)/(40 - 4 - 4)) = 1,
    which is below the current allocation, so line 22 keeps 2 and the
    iteration is immediately at a fixed point.
    """

    t1 = two_request_task(1, period=40.0)
    t2 = two_request_task(2, period=40.0)

    result = fifo_fixed_point(
        tasks=[t1, t2],
        available_cores=32,
        initial_cores={1: 2, 2: 2},
    )

    assert result.schedulable
    assert result.cores == {1: 2, 2: 2}
    assert result.blocking[1].work_blocking == pytest.approx(5.0)
    assert result.blocking[1].critical_path_blocking == pytest.approx(4.0)


def test_fixed_point_diverges_and_reports_unschedulable_when_slack_is_tiny():
    """
    A real property of Dinh's analysis, not a defect.

    Lemma 5's inter-task work blocking scales with n_j, so when both
    contending tasks grow, blocking grows too. With D - L - BL down to 1-2
    time units the core count runs away:

        n1=n2=2  -> BC=5,  BL=4, slack 2 -> n'=6
        n1=n2=6  -> BC=13, BL=5, slack 1 -> n'=18
        n1=n2=18 -> BC=37, BL=5, slack 1 -> n'=42

    Algorithm 1 lines 15-17 stop this by rejecting once the total demand
    exceeds the platform, which is the correct verdict: the task set really
    is not schedulable under FIFO spin locks at this deadline.
    """

    t1, t2 = two_request_task(1), two_request_task(2)

    result = fifo_fixed_point(
        tasks=[t1, t2],
        available_cores=32,
        initial_cores={1: 2, 2: 2},
    )

    assert not result.schedulable
    assert "exceeds 32 available" in result.reason
    assert result.iterations > 1


def test_fixed_point_never_decreases_an_allocation():
    """[PAPER] Algorithm 1 line 22: keep the previous value if larger."""

    t1 = two_request_task(1, period=40.0)
    t2 = two_request_task(2, period=40.0)

    result = fifo_fixed_point(
        tasks=[t1, t2],
        available_cores=64,
        initial_cores={1: 8, 2: 8},
    )

    assert result.schedulable
    # Equation (1) would ask for far fewer, but line 22 keeps 8.
    assert result.cores == {1: 8, 2: 8}


def test_paper_single_step_update_matches_when_the_other_task_is_fixed():
    """
    [PAPER] Section 6.1 analyses t1 only, with n2 left at 2, and reports
    n'1 = 6. Reproduced exactly.
    """

    t1, t2 = two_request_task(1), two_request_task(2)
    cores = {1: 2, 2: 2}

    work, _ = work_blocking(t1, cores, [t1, t2])
    path, _ = critical_path_blocking(t1, cores, [t1, t2])

    assert required_cores_with_blocking(
        t1.wcet, t1.critical_path_length, t1.deadline, work, path
    ) == 6


def test_fixed_point_rejects_when_total_demand_exceeds_the_platform():
    t1, t2 = two_request_task(1), two_request_task(2)

    result = fifo_fixed_point(
        tasks=[t1, t2],
        available_cores=4,
        initial_cores={1: 2, 2: 2},
    )

    assert not result.schedulable
    assert "exceeds 4 available" in result.reason


def test_fixed_point_rejects_when_inflated_span_exceeds_deadline():
    """Long critical sections push L + BL past D."""

    tasks = []
    for task_id in (1, 2, 3):
        task = parallel_task([50.0, 50.0], period=60.0, task_id=task_id)
        for node in task.real_nodes():
            node.segments = [Segment(10.0), Segment(40.0, resource_id=1)]
        tasks.append(task)

    result = fifo_fixed_point(
        tasks=tasks,
        available_cores=64,
        initial_cores={t.id: 2 for t in tasks},
    )

    assert not result.schedulable
    assert "inflated critical path" in result.reason


def test_no_shared_resources_gives_zero_blocking():
    a = parallel_task([50.0, 50.0], period=200.0, task_id=1)
    b = parallel_task([50.0, 50.0], period=200.0, task_id=2)

    result = fifo_fixed_point(
        tasks=[a, b],
        available_cores=16,
        initial_cores={1: 1, 2: 1},
    )

    assert result.schedulable
    assert result.blocking[1].work_blocking == 0.0
    assert result.blocking[1].critical_path_blocking == 0.0
    assert result.cores == {1: 1, 2: 1}


# =====================================================================
# Contention scope (project integration)
# =====================================================================

def test_contention_scope_restricts_inter_task_blocking(paper_example):
    """
    [INTEGRATION] Tasks on different servers do not share a spin lock.
    Excluding a task from the contention set must remove its inter-task
    contribution, leaving only intra-task blocking.
    """

    t1, t2 = paper_example
    cores = {1: 2, 2: 2}

    both, _ = work_blocking(t1, cores, [t1, t2])
    alone, _ = work_blocking(t1, cores, [t1])

    assert both == pytest.approx(5.0)
    assert alone == pytest.approx(1.0)      # intra-task only
    assert alone < both


def test_more_contenders_never_reduce_blocking(paper_example):
    t1, t2 = paper_example
    t3 = two_request_task(3)
    cores = {1: 2, 2: 2, 3: 2}

    two, _ = work_blocking(t1, cores, [t1, t2])
    three, _ = work_blocking(t1, cores, [t1, t2, t3])

    assert three >= two
