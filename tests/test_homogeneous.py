"""
Federated core sizing on identical processors.

Reference bound, from three supplied papers that agree:

    [PAPER] Dinh et al., Section 2, Lemma 1 (after Li et al.):
        m_i = ceil( (C_i - L_i) / (D_i - L_i) )
    [PAPER] Jiang et al. (LPP), Section 5: same expression as the no-lock
        starting point of their iterative m_i computation.
    [PAPER] Voudouris Eq. (9) with identical speeds (m = P):
        R(m) = L + (C - L)/m, i.e. Graham's bound.
"""

from __future__ import annotations

import pytest

from allocation.candidate import (
    AllocationStrategy,
    ExecutionMode,
    PlatformState,
    evaluate_task_on_server,
)
from allocation.homogeneous import (
    ClusterSizing,
    required_cores,
    response_bound,
    scaled_span,
    scaled_work,
    size_federated_cluster,
    utilization,
)
from model import group_by_server
from tests.helpers import cores, chain_task, parallel_task


# =====================================================================
# Scaled workload
# =====================================================================

def test_work_and_span_scale_with_processor_speed():
    """Both C and L scale. The span is not speed-invariant."""

    task = parallel_task([20.0] * 10, period=100.0)   # C = 200, L = 20

    slow = cores([1.0])[0]
    fast = cores([4.0])[0]

    assert scaled_work(task, slow) == pytest.approx(200.0)
    assert scaled_span(task, slow) == pytest.approx(20.0)

    assert scaled_work(task, fast) == pytest.approx(50.0)
    assert scaled_span(task, fast) == pytest.approx(5.0)


def test_span_of_a_chain_is_the_whole_work():
    task = chain_task([10.0] * 5, period=100.0)
    core = cores([2.0])[0]

    assert scaled_work(task, core) == pytest.approx(25.0)
    assert scaled_span(task, core) == pytest.approx(25.0)


def test_utilization_uses_scaled_work():
    task = parallel_task([20.0] * 10, period=100.0)

    assert utilization(task, cores([1.0])[0]) == pytest.approx(2.0)
    assert utilization(task, cores([4.0])[0]) == pytest.approx(0.5)


# =====================================================================
# The bound
# =====================================================================

def test_response_bound_matches_graham():
    """R(m) = L + (C - L)/m, hand-computed for C = 200, L = 20."""

    assert response_bound(200.0, 20.0, 1) == pytest.approx(200.0)
    assert response_bound(200.0, 20.0, 2) == pytest.approx(110.0)
    assert response_bound(200.0, 20.0, 3) == pytest.approx(80.0)
    assert response_bound(200.0, 20.0, 4) == pytest.approx(65.0)


def test_response_bound_tends_to_the_span():
    assert response_bound(200.0, 20.0, 100_000) == pytest.approx(
        20.0, abs=1e-2
    )


def test_response_bound_at_m_one_is_the_sequential_time():
    assert response_bound(200.0, 20.0, 1) == 200.0


def test_required_cores_matches_dinh_lemma_1():
    """ceil((200 - 20) / (100 - 20)) = ceil(2.25) = 3."""

    assert required_cores(200.0, 20.0, 100.0) == 3


def test_required_cores_is_consistent_with_the_bound():
    """m must be the SMALLEST count whose bound meets the deadline."""

    work, span, deadline = 200.0, 20.0, 100.0

    m = required_cores(work, span, deadline)

    assert response_bound(work, span, m) <= deadline
    assert response_bound(work, span, m - 1) > deadline


@pytest.mark.parametrize(
    "work, span, deadline, expected",
    [
        (200.0, 20.0, 100.0, 3),     # ceil(180/80)  = ceil(2.25)
        (240.0, 30.0, 100.0, 3),     # ceil(210/70)  = 3 exactly
        (100.0, 10.0, 100.0, 1),     # already fits, clamped to 1
        (300.0, 50.0, 100.0, 5),     # ceil(250/50)  = 5 exactly
        (1000.0, 10.0, 100.0, 11),   # ceil(990/90)  = 11
    ],
)
def test_required_cores_table(work, span, deadline, expected):
    assert required_cores(work, span, deadline) == expected


def test_exact_division_does_not_round_up():
    """ceil(210/70) = 3, not 4."""

    assert required_cores(240.0, 30.0, 100.0) == 3
    assert response_bound(240.0, 30.0, 3) == pytest.approx(100.0)


def test_no_number_of_cores_helps_when_span_exceeds_deadline():
    assert required_cores(200.0, 100.0, 100.0) is None
    assert required_cores(200.0, 150.0, 100.0) is None


def test_federated_path_always_needs_at_least_two_cores():
    """
    Dinh's Lemma 1 assumes u_i > 1. Here the sequential path is tried
    first, so the federated path is only reached when the DAG does not fit
    on one processor - and then the formula necessarily yields m >= 2.
    """

    # C = 101 > D = 100, so u > 1.
    assert required_cores(101.0, 1.0, 100.0) >= 2


# =====================================================================
# Cluster sizing
# =====================================================================

def test_sizing_takes_cores_in_ascending_id():
    """Identical processors carry no ranking information."""

    task = parallel_task([20.0] * 10, period=100.0)
    available = cores([1.0] * 5, server_id=1, first_id=10)

    sizing = size_federated_cluster(task, available)

    assert sizing.feasible
    assert sizing.core_ids == (10, 11, 12)
    assert sizing.bound == pytest.approx(80.0)


def test_sizing_reports_the_bound_ladder():
    task = parallel_task([20.0] * 10, period=100.0)
    available = cores([1.0] * 4)

    sizing = size_federated_cluster(task, available)

    assert [step.bound for step in sizing.steps] == pytest.approx(
        [200.0, 110.0, 80.0, 65.0]
    )
    assert [step.schedulable for step in sizing.steps] == [
        False, False, True, True,
    ]


def test_sizing_fails_when_the_server_has_too_few_cores():
    task = parallel_task([20.0] * 10, period=100.0)
    available = cores([1.0] * 2)

    sizing = size_federated_cluster(task, available)

    assert not sizing.feasible
    assert sizing.required == 3
    assert sizing.available == 2
    assert "only 2 free" in sizing.reason


def test_sizing_fails_when_the_span_exceeds_the_deadline():
    task = chain_task([30.0] * 5, period=100.0)   # L = C = 150
    available = cores([1.0] * 8)

    sizing = size_federated_cluster(task, available)

    assert not sizing.feasible
    assert sizing.required is None
    assert ">= D=100" in sizing.reason


def test_sizing_fails_cleanly_with_no_cores():
    task = parallel_task([20.0] * 10, period=100.0)

    sizing = size_federated_cluster(task, [])

    assert not sizing.feasible
    assert "no processor is free" in sizing.reason


def test_sizing_refuses_a_cluster_spanning_two_servers():
    task = parallel_task([20.0] * 10, period=100.0)

    mixed = (
        cores([1.0], server_id=None, first_id=0)
        + cores([1.0], server_id=1, first_id=1)
    )

    with pytest.raises(ValueError, match="more than one server"):
        size_federated_cluster(task, mixed)


def test_sizing_refuses_a_non_uniform_server():
    """
    The bound assumes IDENTICAL processors, so a mixed-speed server is
    rejected rather than silently averaged. That case belongs to the
    optional PV/FTSC strategy.
    """

    task = parallel_task([20.0] * 10, period=100.0)
    mixed = cores([1.0, 2.0], server_id=1, first_id=0)

    with pytest.raises(ValueError, match="identical processors"):
        size_federated_cluster(task, mixed)


def test_faster_server_needs_fewer_cores():
    task = parallel_task([20.0] * 10, period=100.0)   # C = 200, L = 20

    slow = size_federated_cluster(task, cores([1.0] * 8, server_id=1))
    fast = size_federated_cluster(task, cores([2.0] * 8, server_id=2))

    # speed 2: C = 100, L = 10 -> ceil(90/90) = 1
    assert slow.required == 3
    assert fast.required == 1


# =====================================================================
# Integration with candidate evaluation
# =====================================================================

def test_homogeneous_is_the_default_strategy():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = group_by_server(cores([1.0] * 5, server_id=None))

    candidate = evaluate_task_on_server(task, servers[0], PlatformState())

    assert candidate.execution_mode is ExecutionMode.FEDERATED
    assert candidate.sizing is not None
    assert candidate.ftsc_result is None
    assert candidate.core_ids == (0, 1, 2)


def test_pv_ftsc_remains_available_as_an_optional_strategy():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = group_by_server(cores([1.0] * 5, server_id=None))

    candidate = evaluate_task_on_server(
        task,
        servers[0],
        PlatformState(),
        strategy=AllocationStrategy.UNRELATED_PV_FTSC,
    )

    assert candidate.execution_mode is ExecutionMode.FEDERATED
    assert candidate.ftsc_result is not None
    assert candidate.sizing is None


def test_both_strategies_agree_on_a_uniform_server():
    """
    They must: FTSC grows one identical processor at a time and stops at the
    first cluster meeting the deadline, and on identical processors
    Voudouris Eq. (9) reduces to the same Graham bound the simplified path
    uses. The simplified path just computes the answer directly.
    """

    servers = group_by_server(cores([1.0] * 8, server_id=None))

    for wcets, period in [
        ([20.0] * 10, 100.0),
        ([30.0] * 8, 100.0),
        ([15.0] * 12, 100.0),
        ([5.0] * 20, 100.0),
    ]:
        task = parallel_task(wcets, period=period)

        simple = evaluate_task_on_server(
            task, servers[0], PlatformState(),
            strategy=AllocationStrategy.HOMOGENEOUS,
        )
        pv = evaluate_task_on_server(
            task, servers[0], PlatformState(),
            strategy=AllocationStrategy.UNRELATED_PV_FTSC,
        )

        assert simple.feasible == pv.feasible
        assert simple.core_ids == pv.core_ids
        assert simple.predicted_compute_bound == pytest.approx(
            pv.predicted_compute_bound
        )


def test_candidate_reports_scaled_work_and_span():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = group_by_server(
        cores([1.0] * 5, server_id=None, first_id=0)
        + cores([4.0] * 2, server_id=1, first_id=5)
    )

    local = evaluate_task_on_server(task, servers[0], PlatformState())
    edge = evaluate_task_on_server(task, servers[1], PlatformState())

    assert local.scaled_work == pytest.approx(200.0)
    assert local.scaled_critical_path == pytest.approx(20.0)

    assert edge.scaled_work == pytest.approx(50.0)
    assert edge.scaled_critical_path == pytest.approx(5.0)


def test_candidate_dependent_mode_still_holds_under_the_simple_path():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = group_by_server(
        cores([1.0] * 5, server_id=None, first_id=0)
        + cores([4.0] * 2, server_id=1, first_id=5)
    )

    local = evaluate_task_on_server(task, servers[0], PlatformState())
    edge = evaluate_task_on_server(task, servers[1], PlatformState())

    assert local.execution_mode is ExecutionMode.FEDERATED
    assert local.num_processors == 3

    assert edge.execution_mode is ExecutionMode.SEQUENTIAL
    assert edge.num_processors == 1


def test_offload_delay_never_inflates_work_or_span():
    from allocation.offload import AggregateCcrOffload

    task = parallel_task([20.0] * 10, period=100.0)
    servers = group_by_server(cores([1.0] * 5, server_id=1, first_id=0))

    candidate = evaluate_task_on_server(
        task,
        servers[0],
        PlatformState(),
        offload=AggregateCcrOffload(ccr=0.5, factor=0.2),
    )

    assert candidate.feasible
    assert candidate.offload_delay == pytest.approx(20.0)

    # Work, span and the compute bound are pure computation.
    assert candidate.scaled_work == pytest.approx(200.0)
    assert candidate.scaled_critical_path == pytest.approx(20.0)
    assert candidate.predicted_compute_bound == pytest.approx(80.0)

    # Transfer time is only added at the end-to-end level.
    assert candidate.predicted_end_to_end_bound == pytest.approx(100.0)
