from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Tuple

from model import Core, Segment, Task

from .adaptive import WaitMode


class NodeStatus(Enum):
    """Runtime state of one real DAG vertex instance."""

    WAITING = auto()
    READY = auto()
    RUNNING = auto()
    SPINNING = auto()      # MSRP busy-wait: core is retained
    SUSPENDED = auto()     # suspension wait: core is released
    COMPLETED = auto()


@dataclass
class NodeInstance:
    """
    Mutable runtime state for one real DAG vertex in one released job.

    ``core_id`` is the fixed HEFT home core. ``current_core_id`` is the
    physical core on which the vertex is actually executing right now.
    the static mapping itself is never rewritten.
    """

    task: Task
    job_index: int
    node_id: int
    release_time: float
    absolute_deadline: float
    core_id: int
    segments: Tuple[Segment, ...]

    status: NodeStatus = NodeStatus.WAITING
    ready_time: Optional[float] = None
    first_start_time: Optional[float] = None
    completion_time: Optional[float] = None

    segment_index: int = 0
    remaining_segment_work: float = 0.0

    predecessor_arrivals: Dict[int, float] = field(default_factory=dict)
    ready_event_scheduled: bool = False

    # Actual execution location. Normally equal to core_id.
    current_core_id: Optional[int] = None

    # Shared-resource state.
    waiting_for_resource: Optional[int] = None
    held_resource: Optional[int] = None

    # MSRP measured busy-waiting.
    spin_started_at: Optional[float] = None
    spin_time: float = 0.0

    # Measured suspension and ready-waiting.
    suspend_started_at: Optional[float] = None
    suspend_time: float = 0.0
    ready_wait_started_at: Optional[float] = None
    ready_wait_time: float = 0.0


    def __post_init__(self) -> None:
        if self.segments:
            self.remaining_segment_work = self.segments[0].length

    @property
    def task_id(self) -> int:
        return self.task.id

    @property
    def priority(self) -> Tuple[float, int, int, int]:
        """Deterministic partitioned-EDF key."""
        return (
            self.absolute_deadline,
            self.task.id,
            self.job_index,
            self.node_id,
        )

    @property
    def current_segment(self) -> Optional[Segment]:
        if self.segment_index >= len(self.segments):
            return None
        return self.segments[self.segment_index]

    @property
    def current_segment_is_critical(self) -> bool:
        segment = self.current_segment
        return segment is not None and segment.is_critical

    @property
    def remaining_work(self) -> float:
        """Total unit-speed work remaining in the whole vertex."""
        if not self.segments or self.segment_index >= len(self.segments):
            return 0.0

        future_work = sum(
            segment.length
            for segment in self.segments[self.segment_index + 1 :]
        )
        return self.remaining_segment_work + future_work


@dataclass(frozen=True)
class LockRequest:
    """
    [PROJECT - EXPERIMENTAL] One entry of the Adaptive V2 queue.

    The waiting MODE is an attribute of the request, not a separate queue.
    That is what lets spinners and suspenders share one ordering authority.

    ``mode`` is the decision the policy made and is never rewritten - a
    forced demotion changes the vertex's runtime STATUS, not this field, so
    the log keeps saying what the policy actually chose.
    """

    node: "NodeInstance"
    mode: WaitMode
    cs_length: float


@dataclass
class ResourceRuntimeState:
    """
    Mutable ownership/queue state for one shared resource.

    MSRP interpretation:
        holder = current lock owner
        wait_queue = FIFO waiters (holder is not in the queue)

    """

    resource_id: int
    holder: Optional[NodeInstance] = None
    wait_queue: Deque[NodeInstance] = field(default_factory=deque)

    # [PROJECT - EXPERIMENTAL] Adaptive V2 only: THE single lock-ordering
    # authority for this resource. Spinners and suspenders live here
    # together, in arrival order, each carrying its own waiting mode, so
    # grant order is arrival order by construction rather than by a
    # comparison that has to be kept correct by hand. The holder is NOT in
    # this queue; it sits in ``holder`` as under every other protocol.
    #
    # Unused by MSRP/FIFO/LPP/Adaptive V1, which keep their own structures.
    request_queue: Deque["LockRequest"] = field(default_factory=deque)

    @property
    def free(self) -> bool:
        return self.holder is None


@dataclass
class JobState:
    """Runtime state of one periodic DAG job."""

    task: Task
    job_index: int
    release_time: float
    absolute_deadline: float
    nodes: Dict[int, NodeInstance]
    completion_time: Optional[float] = None

    @property
    def task_id(self) -> int:
        return self.task.id

    @property
    def completed(self) -> bool:
        return self.completion_time is not None

    @property
    def completed_node_count(self) -> int:
        return sum(
            node.status is NodeStatus.COMPLETED
            for node in self.nodes.values()
        )


@dataclass
class CoreState:
    """Mutable runtime state of one physical processor."""

    core: Core
    ready_heap: List[tuple] = field(default_factory=list)

    running: Optional[NodeInstance] = None
    running_since: Optional[float] = None

    # SRP/MSRP dynamic ceiling for this physical core.
    system_ceiling: float = 0.0

    # (resource_id, previous_system_ceiling, owner_node)
    ceiling_stack: List[Tuple[int, float, NodeInstance]] = field(
        default_factory=list
    )
