import math

import networkx as nx

from model import Core, Node, Task, TaskSet
from simulation import simulate_taskset


def make_task(
    *,
    task_id,
    period,
    node_specs,
    edges,
):
    """
    node_specs: {node_id: (wcet, core_id)}
    edges: [(u, v, comm)] among real nodes

    Dummy source=0 and sink=max(real)+1 are added automatically.
    """

    real_ids = sorted(node_specs)
    sink_id = max(real_ids, default=0) + 1

    graph = nx.DiGraph()
    graph.add_node(0)
    graph.add_node(sink_id)

    nodes = {
        0: Node(0, wcet=0.0, is_dummy=True),
        sink_id: Node(
            sink_id,
            wcet=0.0,
            is_dummy=True,
        ),
    }

    for node_id, (wcet, core_id) in node_specs.items():
        nodes[node_id] = Node(
            node_id,
            wcet=wcet,
            core_id=core_id,
        )
        graph.add_node(node_id)

    for u, v, comm in edges:
        graph.add_edge(u, v, comm=float(comm))

    for node_id in real_ids:
        if graph.in_degree(node_id) == 0:
            graph.add_edge(0, node_id, comm=0.0)

        if graph.out_degree(node_id) == 0:
            graph.add_edge(node_id, sink_id, comm=0.0)

    return Task(
        id=task_id,
        period=float(period),
        graph=graph,
        nodes=nodes,
        source_id=0,
        sink_id=sink_id,
    )


def make_taskset(tasks, cores):
    return TaskSet(
        tasks=list(tasks),
        resources=[],
        cores=list(cores),
    )


def test_single_periodic_single_node_task():
    core = Core(id=0, speed=1.0)
    task = make_task(
        task_id=1,
        period=10,
        node_specs={1: (3.0, 0)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset([task], [core]),
        horizon=10,
    )

    job = result.job(1, 0)

    assert math.isclose(job.completion_time, 3.0)
    assert job.deadline_missed is False
    assert result.all_deadlines_met


def test_two_tasks_on_separate_cores_execute_in_parallel():
    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
    ]

    t1 = make_task(
        task_id=1,
        period=10,
        node_specs={1: (4.0, 0)},
        edges=[],
    )
    t2 = make_task(
        task_id=2,
        period=10,
        node_specs={1: (6.0, 1)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset([t1, t2], cores),
        horizon=10,
    )

    assert math.isclose(
        result.job(1, 0).completion_time,
        4.0,
    )
    assert math.isclose(
        result.job(2, 0).completion_time,
        6.0,
    )


def test_two_tasks_share_core_under_edf():
    core = Core(id=0, speed=1.0)

    later_deadline = make_task(
        task_id=1,
        period=10,
        node_specs={1: (2.0, 0)},
        edges=[],
    )
    earlier_deadline = make_task(
        task_id=2,
        period=5,
        node_specs={1: (1.0, 0)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset(
            [later_deadline, earlier_deadline],
            [core],
        ),
        horizon=4,
    )

    assert math.isclose(
        result.job(2, 0).completion_time,
        1.0,
    )
    assert math.isclose(
        result.job(1, 0).completion_time,
        3.0,
    )


def test_earlier_absolute_deadline_preempts_running_node():
    core = Core(id=0, speed=1.0)

    # At t=0, T2 has deadline 3 and runs first for one unit.
    # T1 then runs from 1 to 3.
    # At t=3, T2 job 1 arrives with absolute deadline 6 and preempts T1,
    # whose absolute deadline is 10.
    t1 = make_task(
        task_id=1,
        period=10,
        node_specs={1: (8.0, 0)},
        edges=[],
    )
    t2 = make_task(
        task_id=2,
        period=3,
        node_specs={1: (1.0, 0)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset([t1, t2], [core]),
        horizon=5,
    )

    t1_slices = result.slices_for(1, 0, 1)

    assert len(t1_slices) >= 2
    assert math.isclose(t1_slices[0].start, 1.0)
    assert math.isclose(t1_slices[0].finish, 3.0)
    assert t1_slices[0].stop_reason == "preemption"

    assert math.isclose(
        result.job(2, 1).completion_time,
        4.0,
    )


def test_successor_waits_for_predecessor_completion():
    core = Core(id=0, speed=1.0)

    task = make_task(
        task_id=1,
        period=10,
        node_specs={
            1: (2.0, 0),
            2: (3.0, 0),
        },
        edges=[(1, 2, 0.0)],
    )

    result = simulate_taskset(
        make_taskset([task], [core]),
        horizon=10,
    )

    successor_slice = result.slices_for(
        1,
        0,
        2,
    )[0]

    assert math.isclose(successor_slice.start, 2.0)
    assert math.isclose(
        result.job(1, 0).completion_time,
        5.0,
    )


def test_same_core_communication_cost_is_zero():
    core = Core(id=0, speed=1.0)

    task = make_task(
        task_id=1,
        period=20,
        node_specs={
            1: (2.0, 0),
            2: (1.0, 0),
        },
        edges=[(1, 2, 100.0)],
    )

    result = simulate_taskset(
        make_taskset([task], [core]),
        horizon=20,
    )

    assert math.isclose(
        result.slices_for(1, 0, 2)[0].start,
        2.0,
    )
    assert math.isclose(
        result.job(1, 0).completion_time,
        3.0,
    )


def test_cross_core_communication_delays_successor():
    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
    ]

    task = make_task(
        task_id=1,
        period=20,
        node_specs={
            1: (2.0, 0),
            2: (1.0, 1),
        },
        edges=[(1, 2, 5.0)],
    )

    result = simulate_taskset(
        make_taskset([task], cores),
        horizon=20,
    )

    successor = result.slices_for(1, 0, 2)[0]

    assert math.isclose(successor.start, 7.0)
    assert math.isclose(
        result.job(1, 0).completion_time,
        8.0,
    )


def test_heterogeneous_core_speed_scales_runtime():
    core = Core(
        id=0,
        speed=2.0,
        server_id=1,
    )

    task = make_task(
        task_id=1,
        period=10,
        node_specs={1: (10.0, 0)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset([task], [core]),
        horizon=10,
    )

    assert math.isclose(
        result.job(1, 0).completion_time,
        5.0,
    )


def test_multiple_periodic_releases():
    core = Core(id=0, speed=1.0)

    task = make_task(
        task_id=1,
        period=4,
        node_specs={1: (1.0, 0)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset([task], [core]),
        horizon=12,
    )

    assert [
        result.job(1, index).completion_time
        for index in range(3)
    ] == [1.0, 5.0, 9.0]


def test_deadline_miss_is_recorded_from_actual_completion():
    core = Core(id=0, speed=1.0)

    task = make_task(
        task_id=1,
        period=5,
        node_specs={1: (6.0, 0)},
        edges=[],
    )

    result = simulate_taskset(
        make_taskset([task], [core]),
        horizon=6.5,
    )

    job0 = result.job(1, 0)

    assert math.isclose(job0.completion_time, 6.0)
    assert job0.deadline_missed is True
    assert not result.all_deadlines_met
