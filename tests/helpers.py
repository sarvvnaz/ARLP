"""Small deterministic task/platform builders for the mapping tests."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx

from model import Core, Node, Segment, Task


SOURCE_ID = 0


def chain_task(
    wcets: Sequence[float],
    period: float,
    task_id: int = 1,
) -> Task:
    """source -> v1 -> v2 -> ... -> vN -> sink."""

    return _build(
        wcets,
        period,
        task_id,
        parallel=False,
    )


def parallel_task(
    wcets: Sequence[float],
    period: float,
    task_id: int = 1,
) -> Task:
    """source -> {v1 ... vN} -> sink, no edges among the real vertices."""

    return _build(
        wcets,
        period,
        task_id,
        parallel=True,
    )


def _build(
    wcets: Sequence[float],
    period: float,
    task_id: int,
    parallel: bool,
) -> Task:

    count = len(wcets)
    sink_id = count + 1

    graph = nx.DiGraph()
    graph.add_nodes_from(range(count + 2))

    if parallel:
        for index in range(1, count + 1):
            graph.add_edge(SOURCE_ID, index)
            graph.add_edge(index, sink_id)
    else:
        graph.add_edge(SOURCE_ID, 1)
        for index in range(1, count):
            graph.add_edge(index, index + 1)
        graph.add_edge(count, sink_id)

    nodes: Dict[int, Node] = {
        SOURCE_ID: Node(id=SOURCE_ID, wcet=0.0, is_dummy=True),
        sink_id: Node(id=sink_id, wcet=0.0, is_dummy=True),
    }

    for index, wcet in enumerate(wcets, start=1):
        nodes[index] = Node(
            id=index,
            wcet=float(wcet),
            segments=[Segment(float(wcet))],
        )

    for u, v in graph.edges:
        graph.edges[u, v]["comm"] = 0.0

    return Task(
        id=task_id,
        period=period,
        graph=graph,
        nodes=nodes,
        source_id=SOURCE_ID,
        sink_id=sink_id,
    )


def cores(
    speeds: Sequence[float],
    server_id: Optional[int] = None,
    first_id: int = 0,
) -> List[Core]:

    return [
        Core(
            id=first_id + index,
            speed=float(speed),
            server_id=server_id,
        )
        for index, speed in enumerate(speeds)
    ]


def unrelated_table(
    rows: Dict[int, Sequence[float]],
    core_ids: Sequence[int],
) -> Dict[Tuple[int, int], float]:
    """{node_id: [wcet on core_ids[0], ...]} -> {(node_id, core_id): wcet}."""

    return {
        (node_id, core_id): float(value)
        for node_id, values in rows.items()
        for core_id, value in zip(core_ids, values)
    }
