from __future__ import annotations

from typing import Tuple

from .state import NodeInstance


def edf_priority(
    node: NodeInstance,
) -> Tuple[float, int, int, int]:
    """
    Partitioned EDF priority.

    Absolute deadline is the scheduling priority. Remaining fields are
    deterministic tie-breakers only; EDF itself does not require them.
    """

    return node.priority


def should_preempt(
    running: NodeInstance,
    candidate: NodeInstance,
) -> bool:
    """Return True when candidate has a strictly better EDF key."""

    return edf_priority(candidate) < edf_priority(running)
