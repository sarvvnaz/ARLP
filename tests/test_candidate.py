"""
Per-task / per-server candidate evaluation and whole-task server selection.
"""

from __future__ import annotations

import pytest

from allocation.candidate import (
    ExecutionMode,
    PlatformState,
    SequentialCorePolicy,
    evaluate_task_on_all_servers,
    evaluate_task_on_server,
    select_candidate,
)
from allocation.offload import AggregateCcrOffload, NoOffloadCost
from model import Core, group_by_server
from tests.helpers import cores, parallel_task


def platform(local_speeds, edge_specs):
    """edge_specs: {server_id: [speeds]} -> deterministic server list."""

    all_cores = cores(local_speeds, server_id=None, first_id=0)
    next_id = len(all_cores)

    for server_id in sorted(edge_specs):
        speeds = edge_specs[server_id]
        all_cores += cores(speeds, server_id=server_id, first_id=next_id)
        next_id += len(speeds)

    return group_by_server(all_cores)


# =====================================================================
# Servers
# =====================================================================

def test_group_by_server_is_deterministic_local_first():
    servers = platform([1.0, 1.0], {2: [3.0], 1: [2.0, 2.0]})

    assert [server.name for server in servers] == [
        "Local",
        "Edge1",
        "Edge2",
    ]
    assert servers[0].core_ids == [0, 1]
    assert servers[1].core_ids == [2, 3]
    assert servers[2].core_ids == [4]


def test_server_rejects_cores_from_another_domain():
    from model import Server

    with pytest.raises(ValueError, match="expected"):
        Server(id=1, cores=(Core(id=0, speed=1.0, server_id=None),))


# =====================================================================
# Sequential / P-EDF path
# =====================================================================

def test_sequential_candidate_when_the_dag_fits_on_one_processor():
    task = parallel_task([10.0] * 5, period=100.0)   # C = 50
    servers = platform([1.0], {})
    state = PlatformState()

    candidate = evaluate_task_on_server(task, servers[0], state)

    assert candidate.feasible
    assert candidate.execution_mode is ExecutionMode.SEQUENTIAL
    assert candidate.core_ids == (0,)
    assert candidate.predicted_compute_bound == pytest.approx(50.0)


def test_sequential_tasks_share_a_core_while_load_stays_below_one():
    task = parallel_task([10.0] * 5, period=100.0)   # U = 0.5
    servers = platform([1.0, 1.0], {})
    state = PlatformState()

    first = evaluate_task_on_server(task, servers[0], state)
    assert first.execution_mode is ExecutionMode.SEQUENTIAL

    state.add_sequential(task.id, first.core_ids[0], 0.5)

    other = parallel_task([10.0] * 4, period=100.0, task_id=2)  # U = 0.4
    second = evaluate_task_on_server(other, servers[0], state)

    assert second.execution_mode is ExecutionMode.SEQUENTIAL
    # 0.5 + 0.4 <= 1, and Algorithm 2 line 5 reuses the busy partition.
    assert second.core_ids == first.core_ids


def test_sequential_policy_fastest_picks_the_fastest_free_processor():
    """
    Default policy. Reporting a slower core would understate the server in
    the cross-server comparison.
    """

    task = parallel_task([10.0] * 5, period=100.0)   # C = 50
    servers = platform([], {1: [1.0, 2.0, 5.0]})

    candidate = evaluate_task_on_server(
        task,
        servers[0],
        PlatformState(),
        sequential_policy=SequentialCorePolicy.FASTEST,
    )

    assert candidate.core_ids == (2,)
    assert candidate.predicted_compute_bound == pytest.approx(10.0)


def test_sequential_policy_paper_first_fit_follows_algorithm_2_line_5():
    """[PAPER] First passing partition in index order, even if slower."""

    task = parallel_task([10.0] * 5, period=100.0)
    servers = platform([], {1: [1.0, 2.0, 5.0]})

    candidate = evaluate_task_on_server(
        task,
        servers[0],
        PlatformState(),
        sequential_policy=SequentialCorePolicy.PAPER_FIRST_FIT,
    )

    assert candidate.core_ids == (0,)
    assert candidate.predicted_compute_bound == pytest.approx(50.0)


def test_paper_first_fit_prefers_a_partition_already_in_use():
    task = parallel_task([10.0] * 5, period=100.0)   # U = 0.5
    servers = platform([], {1: [1.0, 1.0]})

    state = PlatformState()
    state.add_sequential(99, 1, 0.4)

    candidate = evaluate_task_on_server(
        task,
        servers[0],
        state,
        sequential_policy=SequentialCorePolicy.PAPER_FIRST_FIT,
    )

    assert candidate.core_ids == (1,)


def test_sequential_candidate_rejected_when_partition_would_exceed_one():
    task = parallel_task([10.0] * 5, period=100.0)   # U = 0.5
    servers = platform([1.0], {})

    state = PlatformState()
    state.add_sequential(99, 0, 0.7)

    candidate = evaluate_task_on_server(task, servers[0], state)

    # 0.7 + 0.5 > 1, and the only core is already a P-EDF partition, so it
    # cannot be taken for an exclusive cluster either.
    assert not candidate.feasible
    assert candidate.sequential_options[0].resulting_load == pytest.approx(1.2)
    assert not candidate.sequential_options[0].feasible


def test_exactly_full_partition_is_accepted():
    task = parallel_task([50.0], period=100.0)   # U = 0.5
    servers = platform([1.0], {})

    state = PlatformState()
    state.add_sequential(99, 0, 0.5)

    candidate = evaluate_task_on_server(task, servers[0], state)

    assert candidate.feasible
    assert candidate.execution_mode is ExecutionMode.SEQUENTIAL


# =====================================================================
# Federated path
# =====================================================================

def test_federated_candidate_when_no_single_processor_suffices():
    # C = 200, L = 20, D = 100. Local needs 3 cores (see FTSC test).
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {})

    candidate = evaluate_task_on_server(task, servers[0], PlatformState())

    assert candidate.feasible
    assert candidate.execution_mode is ExecutionMode.FEDERATED
    assert len(candidate.core_ids) == 3
    assert candidate.predicted_compute_bound == pytest.approx(80.0)

    # [PAPER] Dinh Lemma 1: m = ceil((200 - 20) / (100 - 20)) = 3,
    # R = L + (C - L)/m = 20 + 180/3 = 80.
    assert candidate.sizing.required == 3
    assert candidate.scaled_work == pytest.approx(200.0)
    assert candidate.scaled_critical_path == pytest.approx(20.0)

    # Cluster value is a processor-value concept; the default homogeneous
    # path does not compute one.
    assert candidate.cluster_value == 0.0
    assert candidate.ftsc_result is None


def test_cluster_never_spans_two_servers():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [1.0] * 5})

    for server in servers:
        candidate = evaluate_task_on_server(
            task, server, PlatformState()
        )
        assert candidate.feasible

        domains = {
            core_id_to_server(servers, core_id)
            for core_id in candidate.core_ids
        }
        assert domains == {server.id}


def core_id_to_server(servers, core_id):
    for server in servers:
        if core_id in server.core_ids:
            return server.id
    raise AssertionError(f"core {core_id} belongs to no server")


def test_federated_cluster_cannot_take_a_core_hosting_sequential_tasks():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 4, {})

    state = PlatformState()
    state.add_sequential(99, 0, 0.3)   # core 0 is now a P-EDF partition

    candidate = evaluate_task_on_server(task, servers[0], state)

    assert candidate.feasible
    assert candidate.execution_mode is ExecutionMode.FEDERATED
    assert 0 not in candidate.core_ids


def test_reserved_cores_are_invisible_to_later_candidates():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 3, {})

    state = PlatformState()
    state.reserve_cluster(99, [0])

    candidate = evaluate_task_on_server(task, servers[0], state)

    # Only 2 cores left: (200 + 20) / 2 = 110 > 100.
    assert not candidate.feasible


def test_reserving_a_core_twice_is_rejected():
    state = PlatformState()
    state.reserve_cluster(1, [0])

    with pytest.raises(ValueError, match="already reserved"):
        state.reserve_cluster(2, [0])


def test_reserving_a_sequential_partition_is_rejected():
    state = PlatformState()
    state.add_sequential(1, 0, 0.4)

    with pytest.raises(ValueError, match="hosts sequential tasks"):
        state.reserve_cluster(2, [0])


# =====================================================================
# Candidate-dependent classification (section M)
# =====================================================================

def test_same_task_is_federated_locally_but_sequential_on_a_fast_edge():
    """
    The old global heavy/light split cannot express this: execution mode is
    a property of the (task, server) pair.

        C = 200, T = 100
        local  speed 1 -> U = 2.0  -> needs a cluster
        edge   speed 4 -> U = 0.5  -> fits on one processor
    """

    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [4.0] * 2})

    local = evaluate_task_on_server(task, servers[0], PlatformState())
    edge = evaluate_task_on_server(task, servers[1], PlatformState())

    assert local.execution_mode is ExecutionMode.FEDERATED
    assert len(local.core_ids) == 3

    assert edge.execution_mode is ExecutionMode.SEQUENTIAL
    assert len(edge.core_ids) == 1


def test_faster_processor_gives_the_expected_processor_dependent_wcet():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0], {1: [4.0]})

    local = evaluate_task_on_server(task, servers[0], PlatformState())
    edge = evaluate_task_on_server(task, servers[1], PlatformState())

    assert local.sequential_options[0].sequential_time == pytest.approx(200.0)
    assert edge.sequential_options[0].sequential_time == pytest.approx(50.0)


# =====================================================================
# Purity
# =====================================================================

def test_evaluation_does_not_mutate_platform_state():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [2.0] * 4})

    state = PlatformState()
    state.add_sequential(99, 0, 0.25)
    before = state.copy()

    evaluate_task_on_all_servers(task, servers, state)

    assert state.reserved == before.reserved
    assert state.edf_load == before.edf_load
    assert state.edf_tasks == before.edf_tasks


def test_evaluation_does_not_pin_vertices_to_cores():
    """No HEFT-style node.core_id is produced by the new mapping layer."""

    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {})

    evaluate_task_on_server(task, servers[0], PlatformState())

    assert all(
        node.core_id is None
        for node in task.nodes.values()
    )


# =====================================================================
# Offloading cost
# =====================================================================

def test_local_execution_has_zero_offload_delay():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [1.0] * 5})
    offload = AggregateCcrOffload(ccr=0.5)

    local = evaluate_task_on_server(
        task, servers[0], PlatformState(), offload=offload
    )

    assert local.offload_delay == 0.0
    assert local.predicted_end_to_end_bound == pytest.approx(
        local.predicted_compute_bound
    )


def test_edge_execution_uses_the_task_level_budget_not_internal_edges():
    """
    [INTEGRATION ASSUMPTION] One aggregate charge of CCR * C_i per offloaded
    DAG, NOT a sum over the DAG's internal edges.
    """

    task = parallel_task([20.0] * 10, period=100.0)   # C = 200
    servers = platform([1.0] * 5, {1: [1.0] * 5})
    offload = AggregateCcrOffload(ccr=0.5, factor=0.2)

    # Give every internal edge a large communication cost; it must be ignored.
    for u, v in task.graph.edges:
        task.graph.edges[u, v]["comm"] = 1000.0

    edge = evaluate_task_on_server(
        task, servers[1], PlatformState(), offload=offload
    )

    assert edge.feasible
    assert edge.offload_delay == pytest.approx(0.2 * 0.5 * 200.0)
    assert edge.predicted_end_to_end_bound == pytest.approx(
        edge.predicted_compute_bound + 20.0
    )


def test_offload_factor_scales_the_budget():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0], {1: [1.0]})

    zero = AggregateCcrOffload(ccr=0.5, factor=0.0)
    assert zero.delay(task, servers[1]) == 0.0

    doubled = AggregateCcrOffload(ccr=0.5, factor=2.0)
    assert doubled.delay(task, servers[1]) == pytest.approx(200.0)


# =====================================================================
# Whole-task server selection
# =====================================================================

def test_selection_picks_the_smallest_end_to_end_bound():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [4.0] * 2})
    offload = AggregateCcrOffload(ccr=0.05)   # budget = 10

    candidates = evaluate_task_on_all_servers(
        task, servers, PlatformState(), offload=offload
    )
    chosen = select_candidate(candidates)

    # Local: makespan 80, delay 0     -> 80
    # Edge1: sequential 50, delay 10  -> 60
    assert chosen.server_id == 1
    assert chosen.predicted_end_to_end_bound == pytest.approx(60.0)


def test_changing_edge_speed_changes_the_selected_server():
    task = parallel_task([20.0] * 10, period=100.0)
    offload = AggregateCcrOffload(ccr=0.05)   # budget = 10

    fast = platform([1.0] * 5, {1: [4.0] * 2})
    slow = platform([1.0] * 5, {1: [1.05] * 2})

    fast_choice = select_candidate(
        evaluate_task_on_all_servers(
            task, fast, PlatformState(), offload=offload
        )
    )
    slow_choice = select_candidate(
        evaluate_task_on_all_servers(
            task, slow, PlatformState(), offload=offload
        )
    )

    assert fast_choice.server_id == 1
    assert slow_choice.server_id is None


def test_capacity_pressure_lets_a_slower_server_win():
    """
    Edge1 is strictly faster, but its processors are already committed, so
    the slower local machine wins. Nothing about this is a tuned penalty.
    """

    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [4.0] * 2})

    state = PlatformState()
    state.reserve_cluster(98, [5])
    state.add_sequential(99, 6, 0.95)

    candidates = evaluate_task_on_all_servers(
        task, servers, state, offload=NoOffloadCost()
    )
    chosen = select_candidate(candidates)

    assert chosen.server_id is None
    assert chosen.execution_mode is ExecutionMode.FEDERATED


def test_selection_returns_none_when_nothing_is_feasible():
    task = parallel_task([20.0] * 10, period=10.0)
    servers = platform([1.0], {1: [1.0]})

    candidates = evaluate_task_on_all_servers(
        task, servers, PlatformState()
    )

    assert all(not candidate.feasible for candidate in candidates)
    assert select_candidate(candidates) is None


def test_infeasible_candidates_carry_a_rejection_reason():
    task = parallel_task([20.0] * 10, period=10.0)
    servers = platform([1.0], {})

    candidate = evaluate_task_on_server(
        task, servers[0], PlatformState()
    )

    assert not candidate.feasible
    assert candidate.rejection_reason


def test_selection_is_reproducible():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [4.0] * 2, 2: [4.0] * 2})
    offload = AggregateCcrOffload(ccr=0.05)

    choices = {
        select_candidate(
            evaluate_task_on_all_servers(
                task, servers, PlatformState(), offload=offload
            )
        ).core_ids
        for _ in range(5)
    }

    assert len(choices) == 1


def test_tie_between_identical_servers_breaks_towards_the_lower_server_id():
    task = parallel_task([20.0] * 10, period=100.0)
    servers = platform([1.0] * 5, {1: [4.0] * 2, 2: [4.0] * 2})

    chosen = select_candidate(
        evaluate_task_on_all_servers(
            task, servers, PlatformState(), offload=NoOffloadCost()
        )
    )

    assert chosen.server_id == 1
