import pytest
import math

import networkx as nx

from model import Core, Node, Resource, Segment, Task, TaskSet
from simulation import simulate_taskset



# MSRP is NOT part of the final architecture: the runtime rejects
# protocol="msrp" (see simulation/msrp.py). These runtime tests are kept so
# the implementation stays verifiable if MSRP is ever re-enabled, but they
# cannot run against the shipped simulator.
MSRP_DISABLED = pytest.mark.skip(
    reason="MSRP is retained but not implemented in the final project; "
           "Simulator rejects protocol='msrp'. See simulation/msrp.py."
)


def one_node_task(*, task_id, period, core_id, segments):
    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 2)])
    graph.edges[0, 1]["comm"] = 0.0
    graph.edges[1, 2]["comm"] = 0.0

    wcet = sum(s.length for s in segments)
    nodes = {
        0: Node(0, wcet=0.0, is_dummy=True),
        1: Node(
            1,
            wcet=wcet,
            core_id=core_id,
            segments=list(segments),
        ),
        2: Node(2, wcet=0.0, is_dummy=True),
    }
    return Task(
        id=task_id,
        period=float(period),
        graph=graph,
        nodes=nodes,
        source_id=0,
        sink_id=2,
    )


@MSRP_DISABLED
def test_msrp_global_fifo_spin_delays_second_core():
    # Both jobs release at t=0 and immediately request R1.
    # Deterministic core-id iteration lets C0 acquire first.
    # T1 holds R1 on [0, 3], T2 spins on C1 for 3 time units,
    # then T2 executes its 1-unit critical section on [3, 4].
    t1 = one_node_task(
        task_id=1,
        period=20,
        core_id=0,
        segments=[Segment(3.0, resource_id=1)],
    )
    t2 = one_node_task(
        task_id=2,
        period=20,
        core_id=1,
        segments=[Segment(1.0, resource_id=1)],
    )

    ts = TaskSet(
        tasks=[t1, t2],
        resources=[Resource(1)],
        cores=[Core(0), Core(1)],
    )

    result = simulate_taskset(
        ts,
        horizon=10,
        protocol="msrp",
    )

    assert math.isclose(result.job(1, 0).completion_time, 3.0)
    assert math.isclose(result.job(2, 0).completion_time, 4.0)
    assert math.isclose(result.spin_time, 3.0)


@MSRP_DISABLED
def test_msrp_spinner_keeps_core_and_blocks_earlier_deadline_job():
    # C0 holds R1 from t=0 to t=6.
    holder = one_node_task(
        task_id=1,
        period=20,
        core_id=0,
        segments=[Segment(6.0, resource_id=1)],
    )

    # On C1, urgent J0 runs first from 0 to 1 because D=3. The spinner
    # then requests R1 at t=1 and busy-waits until t=6. Urgent J1 is
    # released at t=3 with absolute deadline 6, but it cannot preempt the
    # MSRP spinner. After R1 is granted, the spinner executes its critical
    # section from 6 to 7, also non-preemptively. Urgent J1 runs at 7.
    spinner = one_node_task(
        task_id=2,
        period=20,
        core_id=1,
        segments=[Segment(1.0, resource_id=1)],
    )
    urgent = one_node_task(
        task_id=3,
        period=3,
        core_id=1,
        segments=[Segment(1.0)],
    )

    ts = TaskSet(
        tasks=[holder, spinner, urgent],
        resources=[Resource(1)],
        cores=[Core(0), Core(1)],
    )

    result = simulate_taskset(
        ts,
        horizon=9,
        protocol="msrp",
    )

    assert math.isclose(result.job(2, 0).completion_time, 7.0)
    assert math.isclose(result.job(3, 1).completion_time, 8.0)
    assert math.isclose(result.spin_time, 5.0)

    spinner_slices = result.slices_for(2, 0, 1)
    assert all(s.stop_reason != "preemption" for s in spinner_slices)


@MSRP_DISABLED
def test_protocol_none_preserves_no_lock_behavior():
    t1 = one_node_task(
        task_id=1,
        period=20,
        core_id=0,
        segments=[
            Segment(1.0),
            Segment(2.0, resource_id=1),
            Segment(1.0),
        ],
    )
    t2 = one_node_task(
        task_id=2,
        period=20,
        core_id=1,
        segments=[Segment(2.0, resource_id=1)],
    )

    ts = TaskSet(
        tasks=[t1, t2],
        resources=[Resource(1)],
        cores=[Core(0), Core(1)],
    )

    result = simulate_taskset(ts, horizon=10, protocol="none")
    assert math.isclose(result.job(1, 0).completion_time, 4.0)
    assert math.isclose(result.job(2, 0).completion_time, 2.0)
    assert math.isclose(result.spin_time, 0.0)
