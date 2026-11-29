from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .platform import Core


LOCAL_SERVER_ID: Optional[int] = None


@dataclass(frozen=True)
class Server:
    """
    One physical execution domain: the local machine, or one edge server.

    [INTEGRATION ASSUMPTION] Voudouris models a single unrelated
    multiprocessor platform and says nothing about several network-separated
    machines. Splitting the platform into servers is this project's
    integration layer.

    The consequence, and the reason this type exists at all, is that a
    federated cluster must never span two servers. Voudouris' GUM scheduler
    migrates a running vertex to a faster idle processor (Algorithm 1, lines
    2-4) and assumes shared platform state; across two machines that would
    silently import network-based inter-core scheduling, distributed memory
    and cross-machine migration, none of which Voudouris, Dinh or Jiang
    provide. FTSC is therefore only ever offered the processors of ONE
    server.
    """

    id: Optional[int]
    cores: Tuple[Core, ...]

    def __post_init__(self) -> None:

        if not self.cores:
            raise ValueError(
                f"server {self.id} has no cores"
            )

        for core in self.cores:

            if core.server_id != self.id:
                raise ValueError(
                    f"core {core.id} has server_id "
                    f"{core.server_id}, expected {self.id}"
                )

    @property
    def is_local(self) -> bool:
        return self.id is LOCAL_SERVER_ID

    @property
    def name(self) -> str:

        if self.is_local:
            return "Local"

        return f"Edge{self.id}"

    @property
    def core_ids(self) -> List[int]:
        return [core.id for core in self.cores]

    @property
    def is_uniform(self) -> bool:
        """
        True when every core of this server has the same speed.

        [PROJECT] The current generator always produces uniform servers, and
        the default homogeneous allocation path requires it. A non-uniform
        server is an internally unrelated multiprocessor and must be handled
        by the optional PV/FTSC strategy instead.
        """

        return len({core.speed for core in self.cores}) == 1

    @property
    def speed(self) -> float:
        """The shared processor speed. Only meaningful when uniform."""

        if not self.is_uniform:
            raise ValueError(
                f"server {self.name} is not uniform; its cores have speeds "
                f"{sorted({core.speed for core in self.cores})}"
            )

        return self.cores[0].speed

    @property
    def num_cores(self) -> int:
        return len(self.cores)


def group_by_server(
    cores: Sequence[Core],
) -> List[Server]:
    """
    Partition a flat core list into execution domains.

    Deterministic order: the local machine first, then edge servers by
    ascending server id. Cores inside a server keep ascending core id, which
    is the tie-breaker every later stage relies on.
    """

    buckets: Dict[Optional[int], List[Core]] = {}

    for core in cores:
        buckets.setdefault(
            core.server_id,
            [],
        ).append(core)

    def server_order(
        server_id: Optional[int],
    ) -> Tuple[int, int]:

        if server_id is LOCAL_SERVER_ID:
            return (0, 0)

        return (1, server_id)

    return [
        Server(
            id=server_id,
            cores=tuple(
                sorted(
                    buckets[server_id],
                    key=lambda core: core.id,
                )
            ),
        )
        for server_id in sorted(
            buckets,
            key=server_order,
        )
    ]
