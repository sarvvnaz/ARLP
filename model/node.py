from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .segment import Segment


@dataclass
class Node:
    """
    One vertex of a DAG task.

    wcet is unit-speed work.

    core_id is None until offline mapping is performed.
    After mapping it becomes the node's fixed processor assignment.
    """

    id: int
    wcet: float = 0.0
    is_dummy: bool = False

    segments: List[Segment] = field(default_factory=list)

    # Static OC-HEFT mapping result later.
    core_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.wcet < 0:
            raise ValueError("node WCET must be >= 0")

    @property
    def resources_used(self) -> List[int]:
        return [
            segment.resource_id
            for segment in self.segments
            if segment.resource_id is not None
        ]

    @property
    def num_critical_sections(self) -> int:
        return len(self.resources_used)

    @property
    def critical_work(self) -> float:
        return sum(
            segment.length
            for segment in self.segments
            if segment.is_critical
        )

    def demand(self, resource_id: int) -> float:
        """
        Unit-speed critical-section work using resource Rq.

        This is an offline workload quantity, not blocking time.
        """
        return sum(
            segment.length
            for segment in self.segments
            if segment.resource_id == resource_id
        )

    def nominal_utilization(self, period: float) -> float:
        if period <= 0:
            raise ValueError("period must be > 0")

        return self.wcet / period