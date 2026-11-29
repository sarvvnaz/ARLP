from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import networkx as nx

from .node import Node


@dataclass
class Task:
    """
    One periodic DAG task.

    This project uses implicit deadlines:

        D_i = T_i
    """

    id: int
    period: float

    graph: nx.DiGraph
    nodes: Dict[int, Node]

    source_id: int
    sink_id: int

    def __post_init__(self) -> None:
        if self.period <= 0:
            raise ValueError("period must be > 0")

    @property
    def deadline(self) -> float:
        return self.period

    def real_nodes(self) -> List[Node]:
        return [
            node
            for node in self.nodes.values()
            if not node.is_dummy
        ]

    @property
    def wcet(self) -> float:
        """
        Total work:

            C_i = sum C_v
        """
        return sum(
            node.wcet
            for node in self.real_nodes()
        )

    @property
    def utilization(self) -> float:
        """
        Nominal task utilization:

            U_i = C_i / T_i
        """
        return self.wcet / self.period

    @property
    def critical_path_length(self) -> float:
        """
        Computation-only critical-path work L_i.

        Communication is intentionally NOT included because communication
        depends on the eventual mapping.
        """
        distance: Dict[int, float] = {}

        for node_id in nx.topological_sort(self.graph):

            predecessor_distances = [
                distance[p]
                for p in self.graph.predecessors(node_id)
            ]

            previous = (
                max(predecessor_distances)
                if predecessor_distances
                else 0.0
            )

            distance[node_id] = (
                previous
                + self.nodes[node_id].wcet
            )

        return distance[self.sink_id]

    @property
    def num_nodes(self) -> int:
        """Number of real computational vertices."""
        return len(self.real_nodes())

    @property
    def num_graph_nodes(self) -> int:
        """Real vertices + dummy source + dummy sink."""
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    def comm_cost(self, u: int, v: int) -> float:
        return float(
            self.graph.edges[u, v].get("comm", 0.0)
        )

    @property
    def resources_used(self) -> List[int]:
        return sorted({
            resource_id
            for node in self.real_nodes()
            for resource_id in node.resources_used
        })

    def access_count(self, resource_id: int) -> int:
        return sum(
            node.resources_used.count(resource_id)
            for node in self.real_nodes()
        )