import networkx as nx
import numpy as np


SOURCE_ID = 0


def generate_dag(
    num_nodes: int,
    edge_probability: float,
    rng: np.random.Generator,
) -> nx.DiGraph:

    sink_id = num_nodes + 1

    graph = nx.DiGraph()

    graph.add_nodes_from(
        range(num_nodes + 2)
    )

    # Real-node dependencies.
    for u in range(
        1,
        num_nodes + 1,
    ):
        for v in range(
            u + 1,
            num_nodes + 1,
        ):

            if rng.uniform() < edge_probability:
                graph.add_edge(u, v)

    # Synthetic source.
    for node_id in range(
        1,
        num_nodes + 1,
    ):
        if graph.in_degree(node_id) == 0:
            graph.add_edge(
                SOURCE_ID,
                node_id,
            )

    # Synthetic sink.
    for node_id in range(
        1,
        num_nodes + 1,
    ):
        if graph.out_degree(node_id) == 0:
            graph.add_edge(
                node_id,
                sink_id,
            )

    return graph