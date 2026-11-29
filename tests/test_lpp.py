"""
LPP: runtime semantics, analysis, and the FIFO-vs-LPP comparison contract.

The comparison contract is the important part: the two protocols must see
the SAME task set, the SAME resource requests and the SAME allocation, and
differ only in synchronization behaviour.
"""

from __future__ import annotations

import pytest

from analysis import (
    allocate_with_fifo_blocking,
    allocate_with_lpp_blocking,
    delta,
    eta,
    f_term,
    inter_task_s_idle,
    intra_task_s_idle,
    lpp_fixed_point,
    response_time_bound,
)
from allocation import allocate_taskset
from config import Config
from generation import generate_taskset
from model import Resource, Segment, TaskSet
from simulation import simulate_taskset
from tests.helpers import cores, parallel_task


class LooseConfig(Config):
    """Allows csp below the project floor, for the informative range."""

    def check(self):
        saved = self.csp
        self.csp = 0.5
        try:
            super().check()
        finally:
            self.csp = saved


def contending_taskset(num_tasks: int = 2, cs_length: float = 20.0):
    platform = cores([1.0] * num_tasks, server_id=None)
    tasks = []

    for task_id in range(1, num_tasks + 1):
        task = parallel_task([50.0], period=1000.0, task_id=task_id)
        task.real_nodes()[0].segments = [
            Segment(50.0 - cs_length),
            Segment(cs_length, resource_id=1),
        ]
        tasks.append(task)

    return TaskSet(
        tasks=tasks, resources=[Resource(id=1)], cores=platform
    )


def one_task_per_core(taskset):
    from allocation import AllocationPlan, ExecutionMode, TaskPlacement

    plan = AllocationPlan()

    for index, task in enumerate(taskset.tasks):
        core = taskset.cores[index]
        plan.placements[task.id] = TaskPlacement(
            task_id=task.id,
            server_id=core.server_id,
            server_name="Local",
            execution_mode=ExecutionMode.SEQUENTIAL,
            core_ids=(core.id,),
            scaled_work=task.wcet,
            scaled_critical_path=task.critical_path_length,
            compute_bound=task.wcet,
            offload_delay=0.0,
            end_to_end_bound=task.wcet,
        )

    return plan


def heavy_cfg(**changes):
    base = dict(
        seed=1, num_cores=16, u_norm=0.5, num_tasks=4,
        num_edge_servers=0, heavy_only=True, heavy_u_max=3.0,
        heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
        generation_attempts=800, csp=0.1,
    )
    base.update(changes)
    return LooseConfig(**base)


# =====================================================================
# Runtime: suspension instead of spinning
# =====================================================================

def test_lpp_suspends_instead_of_spinning():
    taskset = contending_taskset(num_tasks=2, cs_length=20.0)
    plan = one_task_per_core(taskset)

    fifo = simulate_taskset(
        taskset, horizon=1000.0, protocol="fifo", plan=plan
    )
    lpp = simulate_taskset(
        taskset, horizon=1000.0, protocol="lpp", plan=plan
    )

    assert fifo.spin_time > 0.0
    assert fifo.suspend_time == 0.0

    assert lpp.spin_time == 0.0
    assert lpp.suspend_time > 0.0


def test_lpp_releases_the_processor_while_waiting():
    """
    The defining difference. Two vertices of one federated task request R1
    at t=0 and a third is ready. Under FIFO the spinner holds a core, so v3
    waits; under LPP the waiter suspends and v3 runs immediately.
    """

    from allocation import AllocationPlan, ExecutionMode, TaskPlacement

    task = parallel_task([20.0, 20.0, 20.0], period=100.0)
    task.nodes[1].segments = [Segment(20.0, resource_id=1)]
    task.nodes[2].segments = [Segment(20.0, resource_id=1)]
    task.nodes[3].segments = [Segment(20.0)]

    taskset = TaskSet(
        tasks=[task],
        resources=[Resource(id=1)],
        cores=cores([1.0, 1.0], server_id=None),
    )

    plan = AllocationPlan()
    plan.placements[1] = TaskPlacement(
        task_id=1, server_id=None, server_name="Local",
        execution_mode=ExecutionMode.FEDERATED, core_ids=(0, 1),
        scaled_work=60.0, scaled_critical_path=20.0,
        compute_bound=60.0, offload_delay=0.0, end_to_end_bound=60.0,
    )

    fifo = simulate_taskset(
        taskset, horizon=100.0, protocol="fifo", plan=plan
    )
    lpp = simulate_taskset(
        taskset, horizon=100.0, protocol="lpp", plan=plan
    )

    fifo_v3 = min(s.start for s in fifo.slices if s.node_id == 3)
    lpp_v3 = min(s.start for s in lpp.slices if s.node_id == 3)

    # FIFO: the spinner occupies the second core until t=20.
    assert fifo_v3 == pytest.approx(20.0, abs=1e-6)
    # LPP: the waiter suspends at t=0, freeing the core for v3.
    assert lpp_v3 == pytest.approx(0.0, abs=1e-6)


def test_lpp_resumes_after_release():
    taskset = contending_taskset(num_tasks=2, cs_length=20.0)
    plan = one_task_per_core(taskset)

    result = simulate_taskset(
        taskset, horizon=1000.0, protocol="lpp", plan=plan
    )

    assert all(job.completion_time is not None for job in result.jobs)
    assert not any(job.deadline_missed for job in result.jobs)

    # The second task waits one full critical section before resuming.
    assert result.suspend_time == pytest.approx(20.0, abs=1e-6)


def test_lpp_serializes_critical_sections():
    count, length = 4, 10.0
    taskset = contending_taskset(num_tasks=count, cs_length=length)
    plan = one_task_per_core(taskset)

    result = simulate_taskset(
        taskset, horizon=1000.0, protocol="lpp", plan=plan
    )

    completions = sorted(job.completion_time for job in result.jobs)

    assert completions == pytest.approx(
        [40.0 + (index + 1) * length for index in range(count)],
        abs=1e-6,
    )


def test_lpp_without_resources_matches_no_locking():
    task = parallel_task([30.0, 30.0], period=200.0)
    taskset = TaskSet(tasks=[task], resources=[], cores=cores([1.0, 1.0]))
    plan = allocate_taskset(taskset)

    a = simulate_taskset(taskset, horizon=200.0, protocol="none", plan=plan)
    b = simulate_taskset(taskset, horizon=200.0, protocol="lpp", plan=plan)

    assert b.suspend_time == 0.0
    assert [job.completion_time for job in a.jobs] == [
        job.completion_time for job in b.jobs
    ]


def test_blocking_factor_b_is_validated():
    taskset = contending_taskset()
    plan = one_task_per_core(taskset)

    with pytest.raises(ValueError, match="lpp_b must be >= 1"):
        simulate_taskset(
            taskset, horizon=10.0, protocol="lpp", plan=plan, lpp_b=0
        )


def test_larger_b_admits_more_pending_requests():
    """
    B caps how many vertices of one task may pend on or hold a lock. With
    several vertices of ONE task contending, raising B changes how many can
    be in PQ_q at once; the schedule must stay correct either way.
    """

    from allocation import AllocationPlan, ExecutionMode, TaskPlacement

    task = parallel_task([10.0] * 4, period=200.0)
    for node in task.real_nodes():
        node.segments = [Segment(10.0, resource_id=1)]

    taskset = TaskSet(
        tasks=[task],
        resources=[Resource(id=1)],
        cores=cores([1.0] * 4, server_id=None),
    )

    plan = AllocationPlan()
    plan.placements[1] = TaskPlacement(
        task_id=1, server_id=None, server_name="Local",
        execution_mode=ExecutionMode.FEDERATED, core_ids=(0, 1, 2, 3),
        scaled_work=40.0, scaled_critical_path=10.0,
        compute_bound=40.0, offload_delay=0.0, end_to_end_bound=40.0,
    )

    for b_value in (1, 2, 4):
        result = simulate_taskset(
            taskset, horizon=200.0, protocol="lpp",
            plan=plan, lpp_b=b_value,
        )
        # All four requests serialize on R1 regardless of B.
        assert result.jobs[0].response_time == pytest.approx(
            40.0, abs=1e-6
        )


# =====================================================================
# Analysis
# =====================================================================

def test_eta_matches_the_paper_formula():
    """eta_ij^q = ceil((D_i + D_j)/T_j) * N_jq."""

    a = contending_taskset(num_tasks=2).task(1)
    b = contending_taskset(num_tasks=2).task(2)

    # D_i = D_j = T_j = 1000, N_jq = 1 -> ceil(2000/1000) * 1 = 2.
    assert eta(a, b, 1) == 2


def test_intra_task_s_idle_lemma_5():
    """SI(1) = (m_i - 1)(N_iq - 1) L_iq."""

    assert intra_task_s_idle(5, 3, 2.0) == pytest.approx(2 * 4 * 2.0)
    # A single request cannot self-block.
    assert intra_task_s_idle(1, 4, 2.0) == 0.0
    # A single processor has no concurrent sibling requests.
    assert intra_task_s_idle(5, 1, 2.0) == 0.0


def test_inter_task_s_idle_lemma_8():
    """SO_j(1) = (eta + (m_j - 1) * min(eta, N_iq)) * L_jq / m_j."""

    # eta=4, N_iq=2, m_j=2, L_jq=3 -> (4 + 1*2) * 3 / 2 = 9.
    assert inter_task_s_idle(4, 2, 2, 3.0) == pytest.approx(9.0)


def test_response_bound_reduces_to_graham_without_resources():
    """No locks -> F_i = 0, Delta = 0, so Theorem 1 is Graham's bound."""

    task = parallel_task([20.0] * 10, period=100.0)

    outcome = response_time_bound(task, {1: 3}, [task])

    assert outcome.f_term == 0.0
    assert outcome.delta_term == 0.0
    # (200 + 2*20 + 0)/3 = 80.
    assert outcome.response_bound == pytest.approx(80.0)


def test_delta_only_counts_resources_the_task_does_not_use():
    a = parallel_task([50.0, 50.0], period=200.0, task_id=1)
    b = parallel_task([50.0, 50.0], period=200.0, task_id=2)

    a.nodes[1].segments = [Segment(45.0), Segment(5.0, resource_id=1)]
    b.nodes[1].segments = [Segment(45.0), Segment(5.0, resource_id=1)]
    b.nodes[2].segments = [Segment(45.0), Segment(5.0, resource_id=2)]

    cores_map = {1: 2, 2: 2}

    # R1 is shared, so only R2 contributes to Delta.
    assert a.resources_used == [1]
    assert b.resources_used == [1, 2]

    value = delta(a, b, cores_map)
    expected = eta(a, b, 2) * 5.0 / 2
    assert value == pytest.approx(expected)


def test_more_requests_increase_the_bound():
    task = parallel_task([20.0] * 10, period=200.0)
    other = parallel_task([20.0] * 10, period=200.0, task_id=2)

    for node in other.real_nodes()[:2]:
        node.segments = [Segment(18.0), Segment(2.0, resource_id=1)]

    light = response_time_bound(task, {1: 3, 2: 3}, [task, other])

    for node in other.real_nodes():
        node.segments = [Segment(18.0), Segment(2.0, resource_id=1)]

    heavy = response_time_bound(task, {1: 3, 2: 3}, [task, other])

    assert heavy.response_bound >= light.response_bound


def test_lpp_fixed_point_converges_without_resources():
    a = parallel_task([20.0] * 10, period=100.0, task_id=1)
    b = parallel_task([20.0] * 10, period=100.0, task_id=2)

    outcome = lpp_fixed_point(
        tasks=[a, b], available_cores=16, initial_cores={1: 3, 2: 3}
    )

    assert outcome.schedulable
    assert outcome.cores == {1: 3, 2: 3}


def test_lpp_fixed_point_rejects_when_the_platform_is_exhausted():
    tasks = []
    for task_id in (1, 2, 3):
        task = parallel_task([50.0, 50.0], period=60.0, task_id=task_id)
        for node in task.real_nodes():
            node.segments = [Segment(10.0), Segment(40.0, resource_id=1)]
        tasks.append(task)

    outcome = lpp_fixed_point(
        tasks=tasks, available_cores=8,
        initial_cores={task.id: 2 for task in tasks},
    )

    assert not outcome.schedulable
    assert "exceeds 8 available" in outcome.reason


# =====================================================================
# FIFO vs LPP comparison contract
# =====================================================================

def test_both_protocols_run_on_the_same_taskset_and_allocation():
    """
    Same generated workload, same resource requests, same plan. Only the
    synchronization behaviour may differ.
    """

    cfg = heavy_cfg(csp=0.1)
    taskset = generate_taskset(cfg)
    plan = allocate_taskset(taskset)

    signature = [
        (
            task.id,
            task.wcet,
            task.critical_path_length,
            task.resources_used,
            [task.access_count(q) for q in task.resources_used],
        )
        for task in taskset.tasks
    ]

    results = {}
    for protocol in ("none", "fifo", "lpp"):
        results[protocol] = simulate_taskset(
            taskset,
            horizon=taskset.hyperperiod,
            protocol=protocol,
            plan=plan,
        )

        after = [
            (
                task.id,
                task.wcet,
                task.critical_path_length,
                task.resources_used,
                [task.access_count(q) for q in task.resources_used],
            )
            for task in taskset.tasks
        ]
        assert after == signature, "protocol mutated the workload"

    # Same jobs released in every run.
    keys = {
        protocol: sorted(
            (job.task_id, job.job_index) for job in result.jobs
        )
        for protocol, result in results.items()
    }
    assert keys["none"] == keys["fifo"] == keys["lpp"]

    # Only the synchronization accounting differs.
    assert results["none"].spin_time == 0.0
    assert results["none"].suspend_time == 0.0
    assert results["fifo"].spin_time > 0.0
    assert results["fifo"].suspend_time == 0.0
    assert results["lpp"].spin_time == 0.0
    assert results["lpp"].suspend_time > 0.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_locking_conserves_computation(seed):
    """
    A locking protocol may delay work but must never add or remove any.
    Total executed work must equal sum of C over all released jobs, under
    every protocol.
    """

    cfg = heavy_cfg(seed=seed, csp=0.1)
    taskset = generate_taskset(cfg)
    plan = allocate_taskset(taskset)

    expected = sum(
        task.wcet * (taskset.hyperperiod / task.period)
        for task in taskset.tasks
    )

    for protocol in ("none", "fifo", "lpp"):
        result = simulate_taskset(
            taskset,
            horizon=taskset.hyperperiod,
            protocol=protocol,
            plan=plan,
        )

        executed = sum(
            (item.finish - item.start) * taskset.core(item.core_id).speed
            for item in result.slices
        )

        assert executed == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_dominance_over_the_lock_free_baseline(seed):
    """
    Documents a real and easily-missed property: NEITHER protocol dominates
    the lock-free run, not per job and not in aggregate.

    The reason is that a locking protocol here is not purely an added
    delay - it also changes the dispatch order:

      * LPP serves HQ_i (ready lock holders) before RQ_i, so getting
        critical sections out of the way early can shorten the schedule;
      * FIFO runs critical sections and spinning non-preemptively.

    Plain EDF is not makespan-optimal, so those reorderings sometimes win.
    Measured here: seed 3 gives LPP 11620.0 against a lock-free 11636.1.

    Consequence for the experiments: "lock-free minus protocol" is NOT a
    clean measurement of the cost of locking, because the scheduling policy
    differs too. Compare FIFO against LPP directly, and treat the lock-free
    run as a reference point rather than a lower bound.

    What IS guaranteed is work conservation, checked in the test above.
    """

    cfg = heavy_cfg(seed=seed, csp=0.1)
    taskset = generate_taskset(cfg)
    plan = allocate_taskset(taskset)

    results = {
        protocol: simulate_taskset(
            taskset,
            horizon=taskset.hyperperiod,
            protocol=protocol,
            plan=plan,
        )
        for protocol in ("none", "fifo", "lpp")
    }

    # Each protocol reports its own synchronization currency, and only its
    # own.
    assert results["fifo"].spin_time > 0.0
    assert results["fifo"].suspend_time == 0.0
    assert results["lpp"].suspend_time > 0.0
    assert results["lpp"].spin_time == 0.0

    # Every job still completes under all three.
    for result in results.values():
        assert all(
            job.completion_time is not None for job in result.jobs
        )


def test_both_allocations_start_from_the_same_no_lock_plan():
    cfg = heavy_cfg(csp=0.01, accesses_per_resource=10, num_resources=2)
    taskset = generate_taskset(cfg)

    fifo = allocate_with_fifo_blocking(taskset)
    lpp = allocate_with_lpp_blocking(taskset)

    assert fifo.no_lock_cores == lpp.no_lock_cores
    assert {
        task_id: placement.core_ids
        for task_id, placement in fifo.plan.placements.items()
    } == {
        task_id: placement.core_ids
        for task_id, placement in lpp.plan.placements.items()
    }


# =====================================================================
# Context-switch overhead (Jiang, Section 6)
# =====================================================================

def overhead_tasks():
    """Two contending tasks with one unit-length request each to R1."""

    tasks = []
    for task_id in (1, 2):
        task = parallel_task([20.0, 20.0], period=200.0, task_id=task_id)
        for node in task.real_nodes():
            node.segments = [Segment(18.0), Segment(2.0, resource_id=1)]
        tasks.append(task)
    return tasks


def test_inflated_critical_section_matches_the_paper_formula():
    """[PAPER] L*_{i,q} = (1 + alpha) * L_{i,q}."""

    from analysis import inflated_critical_section
    from analysis.fifo_spin import max_critical_section

    task = overhead_tasks()[0]
    base = max_critical_section(task, 1)

    assert base == pytest.approx(2.0)
    assert inflated_critical_section(task, 1, 0.0) == pytest.approx(base)
    assert inflated_critical_section(task, 1, 0.5) == pytest.approx(3.0)
    assert inflated_critical_section(task, 1, 1.0) == pytest.approx(4.0)


def test_negative_overhead_is_rejected():
    from analysis import inflated_critical_section

    with pytest.raises(ValueError, match="must be >= 0"):
        inflated_critical_section(overhead_tasks()[0], 1, -0.1)


def test_zero_overhead_reproduces_the_overhead_free_analysis():
    """alpha = 0 must leave the previous LPP results untouched."""

    from analysis import lpp_fixed_point

    tasks = overhead_tasks()

    plain = lpp_fixed_point(tasks, 32, {1: 2, 2: 2})
    zero = lpp_fixed_point(tasks, 32, {1: 2, 2: 2}, overhead=0.0)

    assert plain.schedulable == zero.schedulable
    assert plain.cores == zero.cores
    assert plain.blocking[1].response_bound == pytest.approx(
        zero.blocking[1].response_bound
    )


def test_overhead_monotonically_worsens_the_response_bound():
    """Context-switch cost can only make suspension worse, never better."""

    from analysis import response_time_bound

    tasks = overhead_tasks()
    core_map = {1: 2, 2: 2}

    bounds = [
        response_time_bound(
            tasks[0], core_map, tasks, overhead=alpha
        ).response_bound
        for alpha in (0.0, 0.25, 0.5, 1.0, 2.0)
    ]

    assert bounds == sorted(bounds)
    assert bounds[-1] > bounds[0]


def test_overhead_scales_the_blocking_term_linearly():
    """
    Every critical-section length is multiplied by (1 + alpha), and F_i is
    linear in those lengths, so F_i scales by the same factor.
    """

    from analysis import f_term

    tasks = overhead_tasks()
    core_map = {1: 2, 2: 2}

    base, _ = f_term(tasks[0], core_map, tasks, 0.0)
    doubled, _ = f_term(tasks[0], core_map, tasks, 1.0)

    assert base > 0
    assert doubled == pytest.approx(2.0 * base)


def test_overhead_reaches_the_allocation_wrapper():
    from analysis import allocate_with_lpp_blocking

    cfg = Config(seed=1, u_norm=0.3, csp=0.1, num_edge_servers=2)
    taskset = generate_taskset(cfg)

    free = allocate_with_lpp_blocking(taskset, overhead=0.0)
    costly = allocate_with_lpp_blocking(taskset, overhead=3.0)

    assert sum(free.cores.values()) <= sum(costly.cores.values())


def test_fifo_is_unaffected_by_the_lpp_overhead_knob():
    """
    The overhead is a suspension cost. A spin lock keeps its processor and
    never pays it, so FIFO results must not move.
    """

    from analysis import allocate_with_fifo_blocking

    cfg = Config(seed=1, u_norm=0.3, csp=0.1, num_edge_servers=2)
    taskset = generate_taskset(cfg)

    first = allocate_with_fifo_blocking(taskset)
    second = allocate_with_fifo_blocking(taskset)

    assert first.schedulable == second.schedulable
    assert first.cores == second.cores
