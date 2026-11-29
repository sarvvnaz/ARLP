from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any


class EventKind(Enum):
    JOB_RELEASE = auto()
    NODE_READY = auto()


@dataclass(frozen=True)
class Event:
    time: float
    sequence: int
    kind: EventKind
    payload: Any

    def heap_key(self) -> tuple:
        return (
            self.time,
            self.sequence,
            self,
        )
