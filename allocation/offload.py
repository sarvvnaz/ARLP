"""
Task-level offloading cost.

[INTEGRATION ASSUMPTION] This whole module is a project integration, not a
result from any supplied paper. Voudouris analyses one multiprocessor
platform and never models a transfer between machines.

It is worth being precise about what the original project specification
does and does not give us. The specification defines communication only
between two vertices:

    AverageCommunication = CCR * C_i
    comm(v_a, v_b)       = U(0.5 * Average, 1.5 * Average)

and states that this cost applies ONLY when the two vertices execute on
processors belonging to two DIFFERENT servers.

Under whole-task offloading every real vertex of a DAG runs inside one
server. By the specification's own rule, therefore, the total inter-vertex
communication of an offloaded DAG is exactly ZERO. The specification does
not contain a task-level transfer cost at all.

Charging nothing for offloading would make an edge server strictly better
than local whenever it is faster, which is not a meaningful experiment. So
this project introduces a task-level cost, and it is stated here rather
than buried in the allocator:

  * local execution costs nothing;
  * edge execution costs one aggregate transfer budget for the whole DAG.

The default budget reuses the specification's own aggregate quantity,
CCR * C_i, once per offloaded task. That is a deliberate reuse of an
existing generated quantity so no new random model is introduced. It is NOT
derived from the specification and NOT a theorem.

Explicitly not done here, because nothing in the sources supports it:
  * charging every internal DAG edge;
  * inventing a bandwidth or a data size;
  * doubling the cost for a round trip.

The interface is one function so a more detailed transfer model can replace
it without touching the allocator.
"""

from __future__ import annotations

from typing import Protocol

from model import Task
from model.server import Server


class OffloadModel(Protocol):

    def delay(self, task: Task, server: Server) -> float:
        ...


class NoOffloadCost:
    """Every server is free. Useful for isolating mapping effects in tests."""

    def delay(self, task: Task, server: Server) -> float:
        return 0.0


class AggregateCcrOffload:
    """
    [INTEGRATION ASSUMPTION] Task-level transfer budget:

        local:  0
        edge:   factor * CCR * C_i

    charged ONCE for the whole DAG, not per edge.
    """

    def __init__(
        self,
        ccr: float,
        factor: float = 1.0,
    ) -> None:

        if ccr <= 0:
            raise ValueError("ccr must be > 0")

        if factor < 0:
            raise ValueError("offload factor must be >= 0")

        self.ccr = ccr
        self.factor = factor

    def delay(self, task: Task, server: Server) -> float:

        if server.is_local:
            return 0.0

        return (
            self.factor
            * self.ccr
            * task.wcet
        )


def offload_model_from_config(cfg) -> OffloadModel:
    """Build the configured offload model for an experiment."""

    return AggregateCcrOffload(
        ccr=cfg.ccr,
        factor=getattr(cfg, "offload_factor", 1.0),
    )
