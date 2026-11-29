from __future__ import annotations

from typing import Dict, Protocol, Tuple

from .node import Node
from .platform import Core


class WcetModel(Protocol):
    """
    Processor-dependent WCET.

    [PAPER] Voudouris et al., Section 2:

        c_x^{i,j}

    is the WCET of vertex tau_{i,j} on processor x, and the unrelated model
    permits an arbitrary value for every (vertex, processor) pair. The paper
    additionally requires

        0 < c_x^{i,j} < inf

    so that every vertex can run on every processor.

    Every Voudouris calculation in this project goes through this interface
    and never touches ``core.speed`` directly, so a genuinely unrelated
    platform can be substituted later without touching the mapping layer.
    """

    def wcet(self, node: Node, core: Core) -> float:
        ...


class UniformSpeedWcet:
    """
    [PROJECT] The generator in this project builds a RELATED (uniform)
    platform: each core carries one scalar speed and

        c_x^{i} = wcet_i / speed_x

    which is a specialization of the unrelated model, not a contradiction of
    it. Voudouris, Section 2, discusses exactly this relationship between the
    related and unrelated models.

    Note that the per-vertex speed

        delta_x^{i} = c_min^{i} / c_x^{i}

    is then identical for every vertex, so within one uniform cluster the
    speed-preference ordering is the same for all vertices. That is expected
    and is not a defect.
    """

    def wcet(self, node: Node, core: Core) -> float:
        return core.exec_time(node.wcet)


class TableWcet:
    """
    Fully unrelated WCETs given explicitly as (node_id, core_id) -> WCET.

    Used to exercise the mapping layer against the general model that
    Voudouris assumes, including hand-computed examples from the paper.
    """

    def __init__(
        self,
        table: Dict[Tuple[int, int], float],
    ) -> None:

        for (node_id, core_id), value in table.items():

            if value < 0:
                raise ValueError(
                    f"WCET of node {node_id} on core "
                    f"{core_id} must be >= 0"
                )

        self._table = dict(table)

    def wcet(self, node: Node, core: Core) -> float:

        key = (node.id, core.id)

        if key not in self._table:
            raise KeyError(
                f"no WCET defined for node {node.id} "
                f"on core {core.id}"
            )

        return self._table[key]


DEFAULT_WCET_MODEL: WcetModel = UniformSpeedWcet()
