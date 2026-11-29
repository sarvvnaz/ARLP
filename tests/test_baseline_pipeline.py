"""
End-to-end baseline: allocation + reservation + lock-free runtime.

No FIFO / LPP here; protocol is "none" throughout.
"""

from __future__ import annotations

import pytest

from allocation import (
    ExecutionMode,
    allocate_taskset,
    allocation_order,
    offload_model_from_config,
)
from allocation.offload import NoOffloadCost
from config import Config
from generation import generate_taskset
from model import TaskSet, group_by_server
from simulation import simulate_taskset
from tests.helpers import cores, parallel_task


def heavy_cfg(**changes) -> Config:
    base = dict(
        seed=1, num_cores=16, u_norm=0.5, num_tasks=4,
        num_edge_servers=0, heavy_only=True, heavy_u_max=3.0,
        heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
        generation_attempts=800, csp=0.1,
    )
    base.update(changes)
    return Config(**base)


# =====================================================================
# Allocation
# =====================================================================

@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_heavy_taskset_allocates_all_tasks_federated(seed):
    ts = generate_taskset(heavy_cfg(seed=seed))
    plan = allocate_taskset(ts)

    assert plan.feasible, plan.unplaced
    assert plan.num_sequential == 0
    assert plan.num_federated == len(ts.tasks)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_clusters_are_disjoint_and_within_one_server(seed):
    ts = generate_taskset(heavy_cfg(seed=seed, num_edge_servers=2))
    servers = group_by_server(ts.cores)
    plan = allocate_taskset(ts, offload=NoOffloadCost())

    seen: set[int] = set()

    for placement in plan.placements.values():
        assert not (seen & set(placement.core_ids)), "clusters overlap"
        seen.update(placement.core_ids)

        domains = {
            server.id
            for server in servers
            for core_id in placement.core_ids
            if core_id in server.core_ids
        }
        assert len(domains) == 1


def test_reserved_cores_match_the_committed_clusters():
    ts = generate_taskset(heavy_cfg())
    plan = allocate_taskset(ts)

    expected = sum(
        placement.num_processors
        for placement in plan.placements.values()
        if placement.execution_mode is ExecutionMode.FEDERATED
    )

    assert plan.reserved_cores == expected


def test_allocation_order_is_hardest_first_and_deterministic():
    ts = generate_taskset(heavy_cfg())
    servers = group_by_server(ts.cores)

    first = [task.id for task in allocation_order(ts.tasks, servers)]
    second = [task.id for task in allocation_order(ts.tasks, servers)]

    assert first == second

    from allocation import peak_processor_demand

    demands = [
        peak_processor_demand(ts.task(task_id), servers)
        for task_id in first
    ]
    assert demands == sorted(demands, reverse=True)


def test_allocation_reports_unplaced_tasks_with_a_reason():
    # 6 heavy tasks cannot fit on 8 local cores.
    cfg = heavy_cfg(num_cores=8, u_norm=1.0, num_tasks=6, heavy_core_limit=8)
    ts = generate_taskset(cfg)
    plan = allocate_taskset(ts)

    assert not plan.feasible
    assert plan.unplaced
    assert all(reason for reason in plan.unplaced.values())


def test_allocation_does_not_pin_vertices():
    """No HEFT affinity is produced or required."""

    ts = generate_taskset(heavy_cfg())
    allocate_taskset(ts)

    assert all(
        node.core_id is None
        for task in ts.tasks
        for node in task.nodes.values()
    )


# =====================================================================
# Lock-free runtime
# =====================================================================

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_federated_taskset_simulates_without_core_pinning(seed):
    ts = generate_taskset(heavy_cfg(seed=seed))
    plan = allocate_taskset(ts)
    assert plan.feasible

    result = simulate_taskset(
        ts, horizon=ts.hyperperiod, protocol="none", plan=plan
    )

    assert result.jobs
    assert all(job.completion_time is not None for job in result.jobs)


def test_federated_runtime_is_work_conserving():
    """
    Two independent vertices, a 2-core cluster: both must run in parallel,
    so the DAG finishes in one vertex-time, not two.

    If the cluster's processors did not share a ready queue, the second
    vertex would wait behind the first on one core.
    """

    task = parallel_task([100.0, 100.0], period=1000.0)
    platform = cores([1.0, 1.0], server_id=None)
    ts = TaskSet(tasks=[task], resources=[], cores=platform)

    plan = allocate_taskset(ts)
    placement = plan.placement_for(task.id)

    # C=200 > D? no. Force the federated path by shrinking the deadline
    # instead: rebuild with a period that makes U > 1.
    task2 = parallel_task([100.0, 100.0], period=150.0, task_id=2)
    ts2 = TaskSet(tasks=[task2], resources=[], cores=platform)
    plan2 = allocate_taskset(ts2)

    placement2 = plan2.placement_for(2)
    assert placement2.execution_mode is ExecutionMode.FEDERATED
    assert placement2.num_processors == 2

    result = simulate_taskset(
        ts2, horizon=150.0, protocol="none", plan=plan2
    )

    first = result.jobs[0]
    # Parallel execution: 100, not 200.
    assert first.response_time == pytest.approx(100.0, abs=1e-6)


def test_sequential_tasks_share_a_partition_at_runtime():
    a = parallel_task([40.0, 40.0], period=200.0, task_id=1)   # U = 0.4
    b = parallel_task([40.0, 40.0], period=200.0, task_id=2)   # U = 0.4
    platform = cores([1.0], server_id=None)

    ts = TaskSet(tasks=[a, b], resources=[], cores=platform)
    plan = allocate_taskset(ts)

    assert plan.feasible
    assert plan.num_sequential == 2
    assert {p.core_ids for p in plan.placements.values()} == {(0,)}

    result = simulate_taskset(
        ts, horizon=200.0, protocol="none", plan=plan
    )

    assert all(job.completion_time is not None for job in result.jobs)
    assert not any(job.deadline_missed for job in result.jobs)


def test_simulation_respects_dag_precedence():
    """A chain is serial no matter how wide the cluster is."""

    from tests.helpers import chain_task

    # C = L = 200 > D would be infeasible, so use a chain that fits.
    task = chain_task([30.0] * 4, period=200.0, task_id=1)   # C = L = 120
    platform = cores([1.0] * 8, server_id=None)
    ts = TaskSet(tasks=[task], resources=[], cores=platform)

    plan = allocate_taskset(ts)
    result = simulate_taskset(
        ts, horizon=200.0, protocol="none", plan=plan
    )

    # Precedence forces 4 x 30 in series regardless of available cores.
    assert result.jobs[0].response_time == pytest.approx(120.0, abs=1e-6)


def test_observed_completion_matches_the_analytical_bound_exactly():
    """
    C=200, L=50, D=120 -> m = ceil(150/70) = 3, bound R(3) = 50 + 150/3 = 100.

    Four 50-unit vertices on 3 processors run 3-then-1, finishing at 100.
    The simulation reproduces the bound exactly, which is a useful check
    that the runtime really is work-conserving over the whole cluster: on
    2 effective processors it would have finished at 150 instead.
    """

    task = parallel_task([50.0] * 4, period=120.0)
    platform = cores([1.0] * 8, server_id=None)
    ts = TaskSet(tasks=[task], resources=[], cores=platform)

    plan = allocate_taskset(ts)
    placement = plan.placement_for(1)

    assert placement.execution_mode is ExecutionMode.FEDERATED
    assert placement.num_processors == 3
    assert placement.compute_bound == pytest.approx(100.0)

    result = simulate_taskset(
        ts, horizon=120.0, protocol="none", plan=plan
    )

    assert result.jobs[0].response_time == pytest.approx(100.0, abs=1e-6)
    assert not result.jobs[0].deadline_missed


def test_mixed_workload_simulates_end_to_end():
    cfg = Config(seed=1, csp=0.1, offload_factor=0.25)
    ts = generate_taskset(cfg)

    plan = allocate_taskset(ts, offload=offload_model_from_config(cfg))
    assert plan.feasible

    result = simulate_taskset(
        ts, horizon=ts.hyperperiod, protocol="none", plan=plan
    )

    assert result.jobs
    assert all(job.completion_time is not None for job in result.jobs)


def test_plan_missing_a_task_is_rejected():
    ts = generate_taskset(heavy_cfg())
    plan = allocate_taskset(ts)
    plan.placements.pop(next(iter(plan.placements)))

    with pytest.raises(ValueError, match="no placement for task"):
        simulate_taskset(ts, horizon=1.0, protocol="none", plan=plan)


def test_resource_invariant_survives_the_whole_pipeline():
    ts = generate_taskset(heavy_cfg())
    plan = allocate_taskset(ts)
    simulate_taskset(ts, horizon=ts.hyperperiod, protocol="none", plan=plan)

    for task in ts.tasks:
        for node in task.real_nodes():
            assert sum(
                segment.length for segment in node.segments
            ) == pytest.approx(node.wcet, abs=1e-9)
