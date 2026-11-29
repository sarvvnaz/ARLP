from dataclasses import dataclass


@dataclass(frozen=True)
class Resource:
    """
    One serially reusable shared resource.

    Runtime ownership and wait queues do not belong here.
    """

    id: int

    def __post_init__(self) -> None:
        if self.id < 1:
            raise ValueError("resource id must be >= 1")

    def __repr__(self) -> str:
        return f"Resource(R{self.id})"