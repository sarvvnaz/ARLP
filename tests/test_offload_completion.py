"""Regression tests for the missing transfer budget and runtime charge."""
from dataclasses import replace
import pytest
from allocation import allocate_taskset
from allocation.candidate import PlatformState, evaluate_task_on_server, ExecutionMode
from allocation.candidate import AllocationStrategy
from allocation.offload import AggregateCcrOffload
from model import TaskSet, group_by_server
from simulation import Simulator
from tests.helpers import parallel_task, chain_task, cores


def test_transfer_consumes_cluster_deadline_budget():
    task = parallel_task([20.0] * 10, period=100)
    server = group_by_server(cores([1.0] * 8, server_id=1))[0]
    candidate = evaluate_task_on_server(task, server, PlatformState(),
                                      offload=AggregateCcrOffload(0.5, 0.4))
    assert candidate.feasible
    assert candidate.num_processors == 5
    assert candidate.predicted_end_to_end_bound == pytest.approx(96)
    assert candidate.scaled_work == 200


def test_transfer_can_force_sequential_task_to_parallelize():
    task = parallel_task([20.0] * 4, period=100)
    server = group_by_server(cores([1.0] * 4, server_id=1))[0]
    candidate = evaluate_task_on_server(task, server, PlatformState(),
                                      offload=AggregateCcrOffload(0.5, 1.0))
    assert candidate.feasible
    assert candidate.execution_mode is ExecutionMode.FEDERATED
    assert candidate.num_processors == 2
    assert candidate.predicted_end_to_end_bound == 90


def test_no_budget_is_rejected():
    task = parallel_task([20.0] * 10, period=100)
    server = group_by_server(cores([1.0] * 8, server_id=1))[0]
    candidate = evaluate_task_on_server(task, server, PlatformState(),
                                      offload=AggregateCcrOffload(0.5))
    assert not candidate.feasible


@pytest.mark.parametrize('protocol', ['none', 'fifo', 'lpp', 'arlp', 'adaptive'])
def test_delay_paid_once_per_job_not_vertex_and_not_speed_scaled(protocol):
    task = chain_task([10, 10], period=100)
    ts = TaskSet([task], [], cores([2.0], server_id=1))
    plan = allocate_taskset(ts, offload=AggregateCcrOffload(0.5, 2.0))
    result = Simulator(ts, plan=plan, protocol=protocol, horizon=200).run()
    assert [j.release_time for j in result.jobs] == [0, 100]
    assert [j.absolute_deadline for j in result.jobs] == [100, 200]
    assert [j.completion_time for j in result.jobs] == [30, 130]


def test_runtime_counts_miss_when_transfer_exceeds_horizon():
    task = chain_task([10], period=100)
    ts = TaskSet([task], [], cores([1.0], server_id=1))
    plan = allocate_taskset(ts)
    plan.placements[task.id] = replace(plan.placements[task.id], offload_delay=110)
    result = Simulator(ts, plan=plan, horizon=100).run()
    assert result.jobs[0].completion_time is None
    assert result.jobs[0].deadline_missed


def test_arlp_alias_selects_v2():
    task = chain_task([10], period=100)
    ts = TaskSet([task], [], cores([1.0]))
    sim = Simulator(ts, plan=allocate_taskset(ts), protocol='arlp')
    assert sim.adaptive_policy_version == 'v2-cahl'


def test_optional_ftsc_sizes_against_transfer_budget():
    task = parallel_task([20.0] * 10, period=100)
    server = group_by_server(cores([1.0] * 8, server_id=1))[0]
    candidate = evaluate_task_on_server(
        task, server, PlatformState(), offload=AggregateCcrOffload(0.5, 0.4),
        strategy=AllocationStrategy.UNRELATED_PV_FTSC)
    assert candidate.feasible
    assert candidate.num_processors == 5
    assert candidate.predicted_end_to_end_bound == pytest.approx(96)


@pytest.mark.parametrize('delay', [-1, float('nan'), float('inf')])
def test_invalid_transfer_is_rejected(delay):
    class InvalidTransfer:
        def delay(self, task, server):
            return delay
    task = chain_task([10], period=100)
    server = group_by_server(cores([1.0], server_id=1))[0]
    with pytest.raises(ValueError, match='finite and nonnegative'):
        evaluate_task_on_server(task, server, PlatformState(), offload=InvalidTransfer())


def test_transfer_leaving_too_few_cores_is_rejected():
    task = parallel_task([20.0] * 10, period=100)
    server = group_by_server(cores([1.0] * 4, server_id=1))[0]
    candidate = evaluate_task_on_server(task, server, PlatformState(),
                                      offload=AggregateCcrOffload(0.5, 0.4))
    assert not candidate.feasible


def test_exact_deadline_is_accepted_and_zero_delay_is_unchanged():
    task = chain_task([20], period=100)
    ts = TaskSet([task], [], cores([1.0], server_id=1))
    for factor, finish in [(0, 20), (8, 100)]:
        plan = allocate_taskset(ts, offload=AggregateCcrOffload(0.5, factor))
        assert plan.feasible
        result = Simulator(ts, plan=plan, horizon=100).run()
        assert result.jobs[0].completion_time == finish
        assert result.all_deadlines_met
