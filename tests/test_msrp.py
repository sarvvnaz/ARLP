import math

import networkx as nx

from model import Core, Node, Resource, Segment, Task, TaskSet
from simulation import build_msrp_metadata, preemption_level


def make_task(task_id, period, core_id, resource_id=None):
    graph = nx.DiGraph([(0, 1), (1, 2)])
    graph.edges[0, 1]["comm"] = 0.0
    graph.edges[1, 2]["comm"] = 0.0

    segments = [
        Segment(length=1.0, resource_id=resource_id)
    ]

    nodes = {
        0: Node(id=0, wcet=0.0, is_dummy=True),
        1: Node(
            id=1,
            wcet=1.0,
            segments=segments,
            core_id=core_id,
        ),
        2: Node(id=2, wcet=0.0, is_dummy=True),
    }

    return Task(
        id=task_id,
        period=period,
        graph=graph,
        nodes=nodes,
        source_id=0,
        sink_id=2,
    )


def test_preemption_level_inverse_period():
    assert preemption_level(10.0) > preemption_level(20.0)
    assert math.isclose(preemption_level(10.0), 0.1)


def test_resource_on_multiple_cores_is_global():
    t1 = make_task(1, 10.0, 0, 1)
    t2 = make_task(2, 20.0, 1, 1)

    ts = TaskSet(
        tasks=[t1, t2],
        cores=[Core(id=0), Core(id=1)],
        resources=[Resource(id=1)],
    )

    metadata = build_msrp_metadata(ts)
    assert metadata.is_global(1)
    assert metadata.resource_access_cores[1] == frozenset({0, 1})


def test_local_resource_ceiling_is_max_user_level():
    t1 = make_task(1, 10.0, 0, 1)
    t2 = make_task(2, 20.0, 0, 1)

    ts = TaskSet(
        tasks=[t1, t2],
        cores=[Core(id=0)],
        resources=[Resource(id=1)],
    )

    metadata = build_msrp_metadata(ts)
    assert metadata.is_local(1)
    assert math.isclose(metadata.ceiling(1, 0), 0.1)


def test_global_resource_ceiling_is_core_wide_max_level():
    t1 = make_task(1, 10.0, 0, 1)
    t2 = make_task(2, 20.0, 0, None)
    t3 = make_task(3, 40.0, 1, 1)
    t4 = make_task(4, 80.0, 1, None)

    ts = TaskSet(
        tasks=[t1, t2, t3, t4],
        cores=[Core(id=0), Core(id=1)],
        resources=[Resource(id=1)],
    )

    metadata = build_msrp_metadata(ts)
    assert math.isclose(metadata.ceiling(1, 0), 0.1)
    assert math.isclose(metadata.ceiling(1, 1), 0.025)
