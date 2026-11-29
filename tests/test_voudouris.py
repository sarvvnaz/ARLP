"""
Voudouris pure calculations.

The unrelated fixture below is built on the worked example the paper itself
gives in Section 2 (Definition 2.4): three processors, a vertex with WCETs
{4, 1, 2}, speeds {0.25, 1, 0.5}, speed-preference {1, 0.5, 0.25}. Every
expected number in this file is hand-computed from that fixture.
"""

from __future__ import annotations

import math

import pytest

from allocation.voudouris import (
    c_min,
    cluster_value,
    critical_path_workload,
    ftsc,
    inflated_pseudo_workload,
    inflated_workload,
    makespan,
    minimum_capacity,
    processor_value,
    sequential_execution_time,
    single_processor_utilization,
    speed,
    speed_preference,
    total_workload,
)
from model import TableWcet
from tests.helpers import cores, parallel_task, unrelated_table


CORE_IDS = (0, 1, 2)


@pytest.fixture
def unrelated_platform():
    return cores([1.0, 1.0, 1.0], server_id=None)


@pytest.fixture
def unrelated_model():
    #            core0  core1  core2
    # vertex 1:     4      1      2
    # vertex 2:     2      4      1
    return TableWcet(
        unrelated_table(
            {
                1: [4.0, 1.0, 2.0],
                2: [2.0, 4.0, 1.0],
            },
            CORE_IDS,
        )
    )


@pytest.fixture
def unrelated_task():
    # Two independent vertices, so W_inf is one vertex, not the chain.
    return parallel_task([4.0, 2.0], period=100.0)


# =====================================================================
# Section 2: per-vertex quantities
# =====================================================================

def test_c_min_is_minimum_over_cluster(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    node = unrelated_task.nodes[1]

    assert c_min(node, unrelated_platform, unrelated_model) == 1.0


def test_c_min_is_relative_to_the_cluster_not_the_platform(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """[PAPER] Corollary 2: W1, W_inf and m are computed w.r.t. K_y."""

    node = unrelated_task.nodes[1]

    # Cluster {core0, core2} excludes the fastest processor for vertex 1.
    subset = [unrelated_platform[0], unrelated_platform[2]]

    assert c_min(node, subset, unrelated_model) == 2.0


def test_speeds_match_the_paper_example(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """WCETs {4, 1, 2} give speeds {0.25, 1, 0.5}."""

    node = unrelated_task.nodes[1]

    observed = [
        speed(node, core, unrelated_platform, unrelated_model)
        for core in unrelated_platform
    ]

    assert observed == [0.25, 1.0, 0.5]


def test_speed_preference_is_non_increasing_and_matches_the_paper(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """[PAPER] Definition 2.4: preference {1, 0.5, 0.25}, so O_2 = 0.5."""

    node = unrelated_task.nodes[1]

    preference = speed_preference(
        node,
        unrelated_platform,
        unrelated_model,
    )

    assert [value for value, _ in preference] == [1.0, 0.5, 0.25]
    assert [core_id for _, core_id in preference] == [1, 2, 0]

    second_highest = preference[1][0]
    assert second_highest == 0.5


def test_speed_preference_ties_break_on_core_id():
    """Homogeneous cluster: PVs tie, order must still be deterministic."""

    task = parallel_task([10.0, 10.0], period=100.0)
    homogeneous = cores([2.0, 2.0, 2.0], server_id=1, first_id=5)

    preference = speed_preference(task.nodes[1], homogeneous)

    assert [value for value, _ in preference] == [1.0, 1.0, 1.0]
    assert [core_id for _, core_id in preference] == [5, 6, 7]


# =====================================================================
# Section 2 / 4: workloads
# =====================================================================

def test_total_workload_sums_c_min(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """[PAPER] Equation (1): W1 = 1 + 1 = 2."""

    assert total_workload(
        unrelated_task,
        unrelated_platform,
        unrelated_model,
    ) == 2.0


def test_critical_path_workload_uses_c_min(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """[PAPER] Equation (3): parallel vertices, so W_inf = max c_min = 1."""

    assert critical_path_workload(
        unrelated_task,
        unrelated_platform,
        unrelated_model,
    ) == 1.0


def test_dummy_vertices_contribute_nothing():
    task = parallel_task([10.0, 20.0], period=100.0)
    platform = cores([1.0])

    assert total_workload(task, platform) == 30.0
    assert critical_path_workload(task, platform) == 20.0


def test_sequential_time_and_utilization(unrelated_model):
    """[PAPER] Equations (4)/(5): S_x = sum_i c_x, U_x = S_x / T."""

    task = parallel_task([4.0, 2.0], period=100.0)
    platform = cores([1.0, 1.0, 1.0])

    # core0 column is {4, 2}; core1 is {1, 4}; core2 is {2, 1}.
    assert sequential_execution_time(
        task, platform[0], unrelated_model
    ) == 6.0
    assert sequential_execution_time(
        task, platform[2], unrelated_model
    ) == 3.0

    assert single_processor_utilization(
        task, platform[0], unrelated_model
    ) == pytest.approx(0.06)


# =====================================================================
# Section 3 / 4: minimum capacity and makespan
# =====================================================================

def test_minimum_capacity_is_a_sum_of_speeds(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """
    [PAPER] Equation (6).

    rank 1: min(1.0, 1.0)   = 1.0
    rank 2: min(0.5, 0.5)   = 0.5
    rank 3: min(0.25, 0.25) = 0.25
                              ----
                              1.75
    """

    assert minimum_capacity(
        unrelated_task,
        unrelated_platform,
        unrelated_model,
    ) == pytest.approx(1.75)


def test_minimum_capacity_is_not_a_core_count(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    capacity = minimum_capacity(
        unrelated_task,
        unrelated_platform,
        unrelated_model,
    )

    assert capacity != len(unrelated_platform)
    assert 0 < capacity <= len(unrelated_platform)


def test_minimum_capacity_equals_p_on_a_homogeneous_cluster():
    """Every speed is 1, so m = P and Equation (9) becomes Graham's bound."""

    task = parallel_task([10.0] * 4, period=100.0)
    homogeneous = cores([2.0, 2.0, 2.0])

    assert minimum_capacity(task, homogeneous) == pytest.approx(3.0)


def test_makespan_matches_hand_computation(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """
    [PAPER] Equations (9)/(10):

        (W1 + (P - 1) * W_inf) / m = (2 + 2 * 1) / 1.75 = 2.285714...
    """

    assert makespan(
        unrelated_task,
        unrelated_platform,
        unrelated_model,
    ) == pytest.approx(4.0 / 1.75)


def test_inflated_workloads_match_equations_7_and_8(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    work = inflated_workload(
        unrelated_task, unrelated_platform, unrelated_model
    )
    pseudo = inflated_pseudo_workload(
        unrelated_task, unrelated_platform, unrelated_model
    )

    assert work == pytest.approx(2.0 / 1.75 * 3)
    assert pseudo == pytest.approx(2 * 1.0 / 1.75 * 3)

    # Theorem 1: X <= (w + wbar) / P.
    assert (work + pseudo) / 3 == pytest.approx(
        makespan(unrelated_task, unrelated_platform, unrelated_model)
    )


def test_single_processor_makespan_is_the_sequential_time(unrelated_model):
    """P = 1 forces c_min = c_x, hence m = 1 and X = S_x."""

    task = parallel_task([4.0, 2.0], period=100.0)
    platform = cores([1.0, 1.0, 1.0])

    for core in platform:
        assert makespan(task, [core], unrelated_model) == pytest.approx(
            sequential_execution_time(task, core, unrelated_model)
        )


def test_homogeneous_makespan_reduces_to_graham():
    """(C + (P-1)L) / P with speed scaling."""

    task = parallel_task([20.0] * 10, period=100.0)
    platform = cores([1.0, 1.0, 1.0])

    # C = 200, L = 20, P = 3, m = 3.
    assert makespan(task, platform) == pytest.approx(
        (200.0 + 2 * 20.0) / 3
    )


# =====================================================================
# Section 5: processor value
# =====================================================================

def test_processor_value_matches_hand_computation(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """
    [PAPER] Equation (13): PV_x = sum_s (1/s) * cnt_{s,x}.

    vertex 1 ranks: core1 -> 1, core2 -> 2, core0 -> 3
    vertex 2 ranks: core2 -> 1, core0 -> 2, core1 -> 3

    PV_core0 = 1/3 + 1/2 = 0.8333...
    PV_core1 = 1/1 + 1/3 = 1.3333...
    PV_core2 = 1/2 + 1/1 = 1.5
    """

    values = {
        core.id: processor_value(
            unrelated_task,
            core,
            unrelated_platform,
            unrelated_model,
        )
        for core in unrelated_platform
    }

    assert values[0] == pytest.approx(1 / 3 + 1 / 2)
    assert values[1] == pytest.approx(1 + 1 / 3)
    assert values[2] == pytest.approx(1 / 2 + 1)


def test_processor_value_is_not_utilization_or_speed(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """PV ranks core2 above core1 even though core1 holds the global min."""

    pv1 = processor_value(
        unrelated_task, unrelated_platform[1], unrelated_platform,
        unrelated_model,
    )
    pv2 = processor_value(
        unrelated_task, unrelated_platform[2], unrelated_platform,
        unrelated_model,
    )

    assert pv2 > pv1


def test_cluster_value_accumulates_processor_values(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    total = cluster_value(
        unrelated_task,
        unrelated_platform,
        reference=unrelated_platform,
        model=unrelated_model,
    )

    # Each vertex contributes 1 + 1/2 + 1/3 across the three processors.
    assert total == pytest.approx(2 * (1 + 1 / 2 + 1 / 3))


def test_processor_values_do_not_tie_on_a_homogeneous_cluster():
    """
    [PAPER] Definition 5.1 makes b_{s,x,y} true for EXACTLY ONE processor per
    rank s, because ProcIndex(O_s) is a single index. So even when every
    processor is equally fast, each vertex must still nominate one processor
    as its 1st preference, one as its 2nd, and so on.

    With the deterministic ascending-core-id tie-break, every vertex ranks
    the cluster identically, and for I vertices the values are

        PV_x = I / rank(x)

    i.e. strictly decreasing in core id, NOT tied. Five vertices over three
    equal cores therefore give 5, 2.5, 1.666...

    This matters for FTSC only in that it fixes the growth order, which on a
    homogeneous cluster is ascending core id - the same deterministic order
    we would have chosen anyway.
    """

    task = parallel_task([10.0] * 5, period=100.0)
    homogeneous = cores([2.0, 2.0, 2.0])

    values = [
        processor_value(task, core, homogeneous)
        for core in homogeneous
    ]

    assert values == pytest.approx([5.0, 2.5, 5.0 / 3.0])
    assert values[0] > values[1] > values[2]


def test_processor_value_ignores_shared_resources():
    """
    Resource metadata must never leak into PV.

    Which processors are computationally valuable for a DAG is a separate
    question from what synchronization an allocation induces; the latter is
    the job of the later FIFO/LPP blocking analysis.
    """

    from model import Segment

    task = parallel_task([10.0, 20.0], period=100.0)
    platform = cores([1.0, 2.0, 3.0])

    before = [
        processor_value(task, core, platform)
        for core in platform
    ]

    # Decompose both vertices into normal/critical sections. Same WCETs.
    task.nodes[1].segments = [
        Segment(4.0),
        Segment(2.0, resource_id=1),
        Segment(4.0),
    ]
    task.nodes[2].segments = [
        Segment(9.0),
        Segment(2.0, resource_id=2),
        Segment(9.0),
    ]

    after = [
        processor_value(task, core, platform)
        for core in platform
    ]

    assert before == after
    assert task.resources_used == [1, 2]


# =====================================================================
# Algorithm 3: FTSC
# =====================================================================

def test_ftsc_grows_the_cluster_in_processor_value_order(
    unrelated_task,
    unrelated_platform,
    unrelated_model,
):
    """PV order is core2 (1.5) > core1 (1.33) > core0 (0.83)."""

    # Deadline of 1 is unreachable, so every iteration is recorded.
    task = parallel_task([4.0, 2.0], period=1.0)

    result = ftsc(task, unrelated_platform, unrelated_model)

    assert not result.feasible
    assert result.preference_order == (2, 1, 0)

    assert [
        iteration.core_ids
        for iteration in result.iterations
    ] == [(2,), (2, 1), (2, 1, 0)]


def test_ftsc_stops_at_the_first_schedulable_cluster():
    """
    Homogeneous local cluster, C = 200, L = 20, D = 100.

        P = 1: 200                  > 100
        P = 2: (200 + 20) / 2 = 110 > 100
        P = 3: (200 + 40) / 3 = 80 <= 100  -> stop
    """

    task = parallel_task([20.0] * 10, period=100.0)
    platform = cores([1.0, 1.0, 1.0, 1.0, 1.0])

    result = ftsc(task, platform)

    assert result.feasible
    assert len(result.core_ids) == 3
    assert result.makespan == pytest.approx(80.0)

    assert [
        iteration.schedulable
        for iteration in result.iterations
    ] == [False, False, True]


def test_ftsc_fails_cleanly_when_no_cluster_is_feasible():
    task = parallel_task([20.0] * 10, period=30.0)
    platform = cores([1.0, 1.0])

    result = ftsc(task, platform)

    assert not result.feasible
    assert result.core_ids == ()
    assert result.cluster_value == 0.0
    assert "meets D=30" in result.reason


def test_ftsc_reports_no_processors_available():
    task = parallel_task([10.0], period=100.0)

    result = ftsc(task, [])

    assert not result.feasible
    assert "no available processors" in result.reason


def test_ftsc_refuses_a_cluster_spanning_two_servers():
    """
    [INTEGRATION ASSUMPTION] A federated cluster must stay inside one
    execution domain; GUM migration across machines is not covered by any
    supplied paper.
    """

    task = parallel_task([10.0], period=100.0)

    mixed = (
        cores([1.0], server_id=None, first_id=0)
        + cores([2.0], server_id=1, first_id=1)
    )

    with pytest.raises(ValueError, match="more than one server"):
        ftsc(task, mixed)


def test_ftsc_paper_literal_loop_excludes_the_full_set():
    """
    [PAPER DEVIATION] Algorithm 3 line 5 reads ``p < |Avail|``, which never
    evaluates the full available set. Default is the inclusive loop; the
    printed form is available for comparison.
    """

    task = parallel_task([20.0] * 10, period=100.0)
    platform = cores([1.0, 1.0, 1.0])

    assert ftsc(task, platform, include_full_set=True).feasible
    assert not ftsc(task, platform, include_full_set=False).feasible


def test_ftsc_is_deterministic():
    task = parallel_task([20.0] * 10, period=100.0)
    platform = cores([1.0, 1.0, 1.0, 1.0])

    first = ftsc(task, platform)
    second = ftsc(task, list(reversed(platform)))

    assert first.core_ids == second.core_ids
    assert math.isclose(first.makespan, second.makespan)
