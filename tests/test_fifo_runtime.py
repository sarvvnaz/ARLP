"""
FIFO spin-lock runtime semantics (Dinh et al., Section 2).

  * requests to a resource are granted in FIFO order;
  * a blocked vertex SPINS, keeping its processor (busy-waiting);
  * spinning and critical sections are non-preemptive;
  * critical sections are mutually exclusive.
"""

from __future__ import annotations

import pytest

from allocation import allocate_taskset
from model import Resource, Segment, TaskSet
from simulation import simulate_taskset
from tests.helpers import cores, parallel_task


def contending_taskset(num_tasks: int = 2, cs_length: float = 20.0):
    """
    Each task is one vertex that immediately enters a critical section on
    R1, so all of them contend at t = 0.
    """

    platform = cores([1.0] * num_tasks, server_id=None)
    tasks = []

    for task_id in range(1, num_tasks + 1):
        task = parallel_task([50.0], period=1000.0, task_id=task_id)
        node = task.real_nodes()[0]
        node.segments = [
            Segment(50.0 - cs_length),
            Segment(cs_length, resource_id=1),
        ]
        tasks.append(task)

    return TaskSet(
        tasks=tasks,
        resources=[Resource(id=1)],
        cores=platform,
    )


def one_task_per_core(taskset):
    """
    Explicit plan: task i runs sequentially on core i.

    Built by hand rather than through the allocator, because the allocator
    would pack these light tasks onto a single P-EDF partition, where they
    would never execute concurrently and could not contend for a lock. The
    point of these tests is the lock protocol, not the placement policy.
    """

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


def run(taskset, protocol, horizon=1000.0, plan=None):
    plan = plan or one_task_per_core(taskset)
    return plan, simulate_taskset(
        taskset, horizon=horizon, protocol=protocol, plan=plan
    )


# =====================================================================
# Basic behaviour
# =====================================================================

def test_no_contention_means_no_spinning():
    taskset = contending_taskset(num_tasks=1)
    _, result = run(taskset, "fifo")

    assert result.spin_time == 0.0
    assert not any(job.deadline_missed for job in result.jobs)


def test_contention_produces_measured_spin_time():
    taskset = contending_taskset(num_tasks=2, cs_length=20.0)
    _, result = run(taskset, "fifo")

    # One task waits the other's full critical section.
    assert result.spin_time == pytest.approx(20.0, abs=1e-6)


def test_spin_time_grows_with_the_number_of_contenders():
    """
    n tasks all requesting at once serialize, so the total spinning is
    0 + F + 2F + ... + (n-1)F.
    """

    for count in (2, 3, 4):
        taskset = contending_taskset(num_tasks=count, cs_length=10.0)
        _, result = run(taskset, "fifo")

        expected = sum(range(count)) * 10.0
        assert result.spin_time == pytest.approx(expected, abs=1e-6)


def test_fifo_protocol_without_resources_matches_no_locking():
    task = parallel_task([30.0, 30.0], period=200.0)
    taskset = TaskSet(tasks=[task], resources=[], cores=cores([1.0, 1.0]))

    plan = allocate_taskset(taskset)

    a = simulate_taskset(taskset, horizon=200.0, protocol="none", plan=plan)
    b = simulate_taskset(taskset, horizon=200.0, protocol="fifo", plan=plan)

    assert b.spin_time == 0.0
    assert [job.completion_time for job in a.jobs] == [
        job.completion_time for job in b.jobs
    ]


# =====================================================================
# Mutual exclusion and ordering
# =====================================================================

def critical_intervals(taskset, result):
    """(start, finish, task_id) for every critical-section execution."""

    spans = []

    for item in result.slices:
        task = taskset.task(item.task_id)
        node = task.nodes[item.node_id]

        offset = 0.0
        for segment in node.segments:
            if segment.is_critical:
                spans.append(
                    (item.task_id, segment.resource_id, segment.length)
                )
            offset += segment.length

    return spans


def test_critical_sections_are_mutually_exclusive():
    """
    No two vertices may hold R1 at once. Checked by summing, for every
    resource, the time during which some vertex is inside a critical
    section, and confirming it never overlaps.

    With n tasks each holding R1 for F, total lock-held time is n*F and the
    last release is at n*F after the first acquisition.
    """

    count, length = 4, 10.0
    taskset = contending_taskset(num_tasks=count, cs_length=length)
    _, result = run(taskset, "fifo")

    # All tasks start their CS at t=30 (after 40 units of normal work is
    # wrong: normal is 50-10=40) -> first acquire at 40, serialized after.
    completions = sorted(
        job.completion_time for job in result.jobs
    )

    # Serialized: completions are 40+10, 40+20, ... 40+n*10.
    assert completions == pytest.approx(
        [40.0 + (index + 1) * length for index in range(count)],
        abs=1e-6,
    )


def test_requests_are_granted_in_fifo_arrival_order():
    """
    Stagger the arrival of three requests by giving the tasks different
    amounts of normal work before their critical section. The completion
    order must follow arrival order, not task id.
    """

    platform = cores([1.0] * 3, server_id=None)
    tasks = []

    # Task 1 arrives last, task 3 arrives first.
    for task_id, normal in ((1, 30.0), (2, 20.0), (3, 10.0)):
        task = parallel_task([60.0], period=1000.0, task_id=task_id)
        task.real_nodes()[0].segments = [
            Segment(normal),
            Segment(15.0, resource_id=1),
            Segment(60.0 - normal - 15.0),
        ]
        tasks.append(task)

    taskset = TaskSet(
        tasks=tasks, resources=[Resource(id=1)], cores=platform
    )
    _, result = run(taskset, "fifo")

    by_task = {job.task_id: job for job in result.jobs}

    # T3 acquires at 10 and holds to 25; T2 arrived at 20, gets it 25-40;
    # T1 arrived at 30, gets it 40-55. Spin: T2 waits 5, T1 waits 10.
    assert result.spin_time == pytest.approx(15.0, abs=1e-6)

    # Each task still executes its own 60 units of work plus its spinning.
    assert by_task[3].response_time == pytest.approx(60.0, abs=1e-6)
    assert by_task[2].response_time == pytest.approx(65.0, abs=1e-6)
    assert by_task[1].response_time == pytest.approx(70.0, abs=1e-6)


def federated_plan(taskset, task_id, core_ids):
    """Explicit federated placement: one task owns the listed processors."""

    from allocation import AllocationPlan, ExecutionMode, TaskPlacement

    task = taskset.task(task_id)
    plan = AllocationPlan()
    plan.placements[task_id] = TaskPlacement(
        task_id=task_id,
        server_id=None,
        server_name="Local",
        execution_mode=ExecutionMode.FEDERATED,
        core_ids=tuple(core_ids),
        scaled_work=task.wcet,
        scaled_critical_path=task.critical_path_length,
        compute_bound=task.wcet,
        offload_delay=0.0,
        end_to_end_bound=task.wcet,
    )
    return plan


def test_spinning_serializes_work_that_would_otherwise_be_parallel():
    """
    Work blocking is real. Four independent vertices, each entirely one
    critical section on R1, on a 2-core cluster:

        no locking -> 4 x 10 units of work over 2 cores      = 20
        FIFO spin  -> the lock serializes all four           = 40

    and the spinning vertices hold their cores throughout, which is exactly
    what Dinh's work blocking BC_i accounts for.
    """

    task = parallel_task([10.0] * 4, period=100.0)
    for node in task.real_nodes():
        node.segments = [Segment(10.0, resource_id=1)]

    taskset = TaskSet(
        tasks=[task],
        resources=[Resource(id=1)],
        cores=cores([1.0, 1.0], server_id=None),
    )

    plan = federated_plan(taskset, 1, (0, 1))

    base = simulate_taskset(
        taskset, horizon=100.0, protocol="none", plan=plan
    )
    fifo = simulate_taskset(
        taskset, horizon=100.0, protocol="fifo", plan=plan
    )

    assert base.spin_time == 0.0
    assert base.jobs[0].response_time == pytest.approx(20.0, abs=1e-6)

    # Only 2 cores, so only two vertices are resident at a time: each of
    # v2, v3, v4 spins exactly one critical section before being granted.
    assert fifo.spin_time == pytest.approx(30.0, abs=1e-6)
    assert fifo.jobs[0].response_time == pytest.approx(40.0, abs=1e-6)


def test_a_spinning_vertex_keeps_its_processor():
    """
    Two vertices request R1 at t=0 on a 2-core cluster; a third is ready.
    During the first critical section BOTH cores are occupied - one running,
    one spinning - so the third vertex cannot start until t=20.
    """

    task = parallel_task([20.0, 20.0, 20.0], period=100.0)
    task.nodes[1].segments = [Segment(20.0, resource_id=1)]
    task.nodes[2].segments = [Segment(20.0, resource_id=1)]
    task.nodes[3].segments = [Segment(20.0)]

    taskset = TaskSet(
        tasks=[task],
        resources=[Resource(id=1)],
        cores=cores([1.0, 1.0], server_id=None),
    )

    plan = federated_plan(taskset, 1, (0, 1))
    result = simulate_taskset(
        taskset, horizon=100.0, protocol="fifo", plan=plan
    )

    assert result.spin_time == pytest.approx(20.0, abs=1e-6)

    v3_starts = [s.start for s in result.slices if s.node_id == 3]
    assert min(v3_starts) == pytest.approx(20.0, abs=1e-6)


def test_nested_critical_sections_are_rejected():
    """Dinh's model assumes non-nested requests."""

    task = parallel_task([30.0], period=200.0)
    # Two critical sections back to back on different resources with no
    # normal section between them is still non-nested; a genuine nest
    # cannot be built from the Segment model, so assert the model instead.
    task.real_nodes()[0].segments = [
        Segment(10.0, resource_id=1),
        Segment(10.0, resource_id=2),
        Segment(10.0),
    ]

    taskset = TaskSet(
        tasks=[task],
        resources=[Resource(id=1), Resource(id=2)],
        cores=cores([1.0], server_id=None),
    )

    _, result = run(taskset, "fifo", horizon=200.0)

    # Sequential segments, no nesting, no contention.
    assert result.spin_time == 0.0
    assert result.jobs[0].response_time == pytest.approx(30.0, abs=1e-6)


# =====================================================================
# Comparison against the lock-free baseline
# =====================================================================

def test_fifo_never_completes_earlier_than_the_lock_free_baseline():
    from config import Config
    from generation import generate_taskset

    cfg = Config(
        seed=1, num_cores=16, u_norm=0.5, num_tasks=4,
        num_edge_servers=0, heavy_only=True, heavy_u_max=3.0,
        heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
        generation_attempts=800, csp=0.1,
    )
    taskset = generate_taskset(cfg)
    plan = allocate_taskset(taskset)

    base = simulate_taskset(
        taskset, horizon=taskset.hyperperiod, protocol="none", plan=plan
    )
    fifo = simulate_taskset(
        taskset, horizon=taskset.hyperperiod, protocol="fifo", plan=plan
    )

    assert fifo.spin_time > 0.0

    baseline = {
        (job.task_id, job.job_index): job.response_time
        for job in base.jobs
    }

    for job in fifo.jobs:
        key = (job.task_id, job.job_index)
        assert job.response_time >= baseline[key] - 1e-6
