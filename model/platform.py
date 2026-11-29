from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Core:
    """
    One physical processor.

    Local:
        server_id = None
        speed = 1.0

    Edge:
        server_id = edge server number
        speed = configurable multiplier
    """

    id: int
    speed: float = 1.0
    server_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError("core id must be >= 0")

        if self.speed <= 0:
            raise ValueError("core speed must be > 0")

    @property
    def is_edge(self) -> bool:
        return self.server_id is not None

    @property
    def name(self) -> str:
        if self.is_edge:
            return f"E{self.server_id}.{self.id}"

        return f"L{self.id}"

    def exec_time(self, work: float) -> float:
        """
        Elapsed time of unit-speed work on this processor:

            C_v,p = C_v / s_p
        """
        if work < 0:
            raise ValueError("work must be >= 0")

        return work / self.speed

    def utilization_of(
        self,
        work: float,
        period: float,
    ) -> float:

        return self.exec_time(work) / period