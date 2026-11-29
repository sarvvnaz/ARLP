from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Segment:
    """
    One sequential piece of a DAG node.

    length:
        Unit-speed execution work.

    resource_id:
        None -> normal section
        int  -> critical section accessing that shared resource
    """

    length: float
    resource_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.length < 0:
            raise ValueError("segment length must be >= 0")

        if self.resource_id is not None and self.resource_id < 1:
            raise ValueError("resource_id must be >= 1")

    @property
    def is_critical(self) -> bool:
        return self.resource_id is not None

    def __repr__(self) -> str:
        if self.is_critical:
            return f"CS(R{self.resource_id}, {self.length:.2f})"

        return f"NS({self.length:.2f})"