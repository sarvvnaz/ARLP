import math

import networkx as nx

from model import Core, Node, Segment, Task


def test_core_speed():
    local = Core(id=0, speed=1.0)

    edge = Core(
        id=1,
        speed=2.0,
        server_id=1,
    )

    assert local.exec_time(100) == 100
    assert edge.exec_time(100) == 50

    assert math.isclose(
        edge.utilization_of(100, 200),
        0.25,
    )


def test_segment():
    normal = Segment(10)

    critical = Segment(
        5,
        resource_id=2,
    )

    assert not normal.is_critical
    assert critical.is_critical
    assert critical.resource_id == 2


def test_task_math():
    #        1(3)
    #       /    \
    # source      3(2) -> sink
    #       \    /
    #        2(4)
    #
    # C = 3 + 4 + 2 = 9
    # L = 4 + 2 = 6

    graph = nx.DiGraph([
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
        (3, 4),
    ])

    nodes = {
        0: Node(0, wcet=0, is_dummy=True),
        1: Node(1, wcet=3),
        2: Node(2, wcet=4),
        3: Node(3, wcet=2),
        4: Node(4, wcet=0, is_dummy=True),
    }

    task = Task(
        id=1,
        period=10,
        graph=graph,
        nodes=nodes,
        source_id=0,
        sink_id=4,
    )

    assert task.wcet == 9
    assert task.utilization == 0.9
    assert task.critical_path_length == 6

    assert task.num_nodes == 3
    assert task.num_graph_nodes == 5