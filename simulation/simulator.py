from __future__ import annotations

from collections import deque
from dataclasses import replace
import heapq
import itertools
import math
from typing import Callable, Deque, Dict, List, Optional, Tuple

import networkx as nx

from model import Segment, Task, TaskSet

from .edf import should_preempt
from .events import Event, EventKind
from .adaptive import (
    AdaptiveLog,
    AlphaOnlyPolicy,
    ContentionAwarePolicy,
    DecisionContext,
    WaitDecision,
    WaitMode,
)
from .msrp import MSRPMetadata, build_msrp_metadata
from .result import ExecutionSlice, JobResult, SimulationResult
from .state import (
    CoreState,
    JobState,
    LockRequest,
    NodeInstance,
    NodeStatus,
    ResourceRuntimeState,
)


EPS = 1e-9


class Simulator:
    """
    Event-driven runtime simulator for statically mapped periodic DAG tasks.

    Supported protocols
    -------------------
    ``none``
        Segment-aware partitioned EDF; critical sections are ordinary work.

    ``lpp``
        Jiang et al. Limited Pending Protocol: suspension-based semaphores
        with per-task suspended queues SQ_i^q, per-resource pending queues
        PQ_q, a blocking factor B limiting how many vertices of one task may
        pend on or hold a lock, lock holders (HQ_i) prioritised over
        ordinary ready vertices (RQ_i), and measured suspension time. A
        waiting vertex RELEASES its processor.

    ``fifo``
        Dinh et al. FIFO-ordered spin locks for parallel tasks under
        federated scheduling: every resource is global, a blocked vertex
        spins non-preemptively holding its core, critical sections run
        non-preemptively, and measured spin time is reported.

    MSRP is implemented in ``simulation/msrp.py`` but is NOT selectable:
    it is not part of the final architecture. See that module's header.

    """

    def __init__(
        self,
        taskset: TaskSet,
        horizon: Optional[float] = None,
        trace: bool = False,
        protocol: str = "none",
        allocation: Optional[object] = None,
        plan: Optional[object] = None,
        lpp_b: int = 1,
        adaptive_context_switch: float = 1.0,
        adaptive_resume: Optional[float] = None,
        suspension_alpha: float = 0.0,
        adaptive_policy_version: str = "v1",
    ) -> None:
        # ``plan`` is an allocation.AllocationPlan. When supplied it replaces
        # the legacy static HEFT node->core mapping:
        #
        #   SEQUENTIAL task -> its P-EDF partition, as before.
        #   FEDERATED task  -> its dedicated cluster. Every processor of the
        #                      cluster SHARES ONE READY QUEUE, so any idle
        #                      cluster processor takes the next ready vertex.
        #                      That makes execution work-conserving, which is
        #                      what the Dinh/Jiang/Voudouris bound assumes,
        #                      and no vertex is pinned to a processor.
        self.plan = plan
        self.taskset = taskset
        self.horizon = (
            taskset.hyperperiod
            if horizon is None
            else float(horizon)
        )
        self.trace = trace

        if self.horizon < 0:
            raise ValueError("horizon must be >= 0")

        if protocol == "arlp":
            protocol = "adaptive"
            adaptive_policy_version = "v2-cahl"
        if protocol not in {"none", "fifo", "lpp", "adaptive"}:
            raise ValueError(f"unknown locking protocol: {protocol}")

        self.protocol = protocol
        self.now = 0.0

        # [PAPER] Jiang et al.: the LPP blocking factor B, the maximum
        # number of vertices of one task that may be pending on or holding
        # a given lock at once. The paper's evaluation finds B = 1 best.
        if lpp_b < 1:
            raise ValueError("lpp_b must be >= 1")

        self.lpp_b = lpp_b

        self.core_states: Dict[int, CoreState] = {
            core.id: CoreState(core=core)
            for core in taskset.cores
        }

        # task_id -> representative processor used to reach the right ready
        # queue at job release. For a federated task this is a handle only.
        self._home_core: Dict[int, int] = {}

        if plan is not None:
            self._install_plan(plan)

        self.resources: Dict[int, ResourceRuntimeState] = {
            resource.id: ResourceRuntimeState(resource_id=resource.id)
            for resource in taskset.resources
        }

        self.msrp: Optional[MSRPMetadata] = (
            build_msrp_metadata(taskset)
            if protocol == "msrp"
            else None
        )

        # LPP queues: SQ_i^q per (task, resource) and PQ_q per resource.
        self._lpp_suspended: Dict[
            Tuple[int, int], Deque[NodeInstance]
        ] = {
            (task.id, resource.id): deque()
            for task in taskset.tasks
            for resource in taskset.resources
        }

        self._lpp_pending: Dict[int, Deque[NodeInstance]] = {
            resource.id: deque()
            for resource in taskset.resources
        }

        # Adaptive: the policy object plus a log of every decision made.
        # The policy is built from the SAME alpha the runtime charges, so
        # the decision rule and the simulator price suspension identically.
        # adaptive_context_switch / adaptive_resume are retained for call
        # compatibility but no longer feed the decision.
        # FINAL ADAPTIVE POLICY = V1 (AlphaOnlyPolicy), an overhead-aware
        # static protocol selector: alpha <= 0.8 -> LPP, else FIFO.
        # The queue-depth-aware V2 prototype is not used and is never
        # constructed; see the EXPERIMENTAL section of simulation/adaptive.py.
        # [PROJECT - EXPERIMENTAL] Which adaptive policy the "adaptive"
        # protocol runs. V1 stays the DEFAULT so no existing experiment
        # changes meaning; V2 must be asked for by name.
        #
        #   "v1"       AlphaOnlyPolicy       static alpha-only selector
        #   "v2-cahl"  ContentionAwarePolicy Contention-Aware Hybrid Lock,
        #                                    a true runtime protocol
        if adaptive_policy_version not in {"v1", "v2-cahl"}:
            raise ValueError(
                f"unknown adaptive policy version: {adaptive_policy_version}"
            )

        self.adaptive_policy_version = adaptive_policy_version

        self.adaptive_policy = None

        if protocol == "adaptive":
            if adaptive_policy_version == "v2-cahl":
                self.adaptive_policy = ContentionAwarePolicy(
                    alpha=suspension_alpha
                )
            else:
                self.adaptive_policy = AlphaOnlyPolicy(alpha=suspension_alpha)

        self.adaptive_log = AdaptiveLog()

        # Arrival timestamps so the V1 release path can honour global FIFO
        # order across the spin queue and LPP's pending queue. V2 does not
        # need them: its single queue already IS the order.
        self._adaptive_arrival: Dict[int, float] = {}
        self._adaptive_b_limited: int = 0
        self._adaptive_demotions: int = 0

        # [PROJECT - EXPERIMENTAL] V2 bookkeeping.
        #   _cs_mean            mean critical-section length per resource,
        #                       a static workload property computed once.
        #   _adaptive_decision  id(node) -> index into adaptive_log, so a
        #                       forced demotion can be attributed to the
        #                       decision it overrode without being counted
        #                       as a decision itself.
        #   _adaptive_charged   id(node) -> True once alpha*L has been
        #                       charged for this waiting episode, so the
        #                       "charged exactly once" invariant is checked
        #                       rather than assumed.
        self._cs_mean: Dict[int, float] = self._compute_cs_means()
        self._adaptive_decision: Dict[int, int] = {}
        self._adaptive_charged: Dict[int, bool] = {}

        # [PAPER-ALIGNED EXPERIMENTAL MODEL]
        # Jiang et al.: L* = (1 + alpha) * L
        #
        # [PAPER] Jiang et al., Section 6, model context-switch cost by
        # inflating each request length in the bound:
        #
        #     L*_{i,q} = (1 + alpha) * L_{i,q}
        #
        # Their evaluation has no simulator, so they never say how a runtime
        # should charge it. Without a runtime counterpart, suspension is
        # free at run time while spinning burns a processor, which makes LPP
        # unconditionally better for reasons that are an artefact of the
        # model rather than of the protocol.
        #
        # The runtime therefore reproduces Jiang's abstraction EXACTLY, per
        # suspended REQUEST:
        #
        #     suspension overhead = alpha * L
        #
        # so a suspended critical section costs (1 + alpha) * L of processor
        # time, matching L* above. This is the TOTAL cost of one suspension
        # episode: alpha * L is NOT charged twice (once to suspend and once
        # to resume), because Jiang's single (1 + alpha) factor already
        # lumps the whole round trip into one term.
        #
        # alpha is a dimensionless ratio in Jiang's abstraction, NOT a
        # measured physical context-switch latency, and should be swept
        # rather than calibrated. alpha = 0 makes suspension free, which
        # reproduces the original zero-overhead LPP behaviour exactly.
        #
        # The charge is added to the request's remaining work, so it
        # consumes simulated processor time and shows up in response times,
        # deadline misses and the overhead metric. Spinning never pays it.
        if suspension_alpha < 0:
            raise ValueError("suspension_alpha must be >= 0")

        self.suspension_alpha = suspension_alpha
        self.suspension_overhead_time: float = 0.0
        self.suspension_events: int = 0

        self.jobs: Dict[Tuple[int, int], JobState] = {}

        self._event_heap: List[tuple] = []
        self._sequence = itertools.count()
        self._ready_sequence = itertools.count()
        self._slices: List[ExecutionSlice] = []

        self._validate_static_mapping()
        self._seed_release_events()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> SimulationResult:
        if self.horizon <= EPS:
            return self._build_result()

        self._settle_current_time()

        while self.now < self.horizon - EPS:
            next_time = min(
                self._next_external_event_time(),
                self._next_segment_boundary_time(),
                self.horizon,
            )

            if math.isinf(next_time):
                next_time = self.horizon

            if next_time < self.now - EPS:
                raise RuntimeError("simulation time moved backwards")

            if next_time <= self.now + EPS:
                self._settle_current_time()
                next_time = min(
                    self._next_external_event_time(),
                    self._next_segment_boundary_time(),
                    self.horizon,
                )
                if next_time <= self.now + EPS:
                    raise RuntimeError("simulator made no progress")

            self._advance_to(next_time)
            self._settle_current_time()

        if abs(self.now - self.horizon) <= EPS:
            self._settle_current_time()

        self._close_running_slices(stop_reason="horizon")
        self._close_open_wait_intervals()
        return self._build_result()

    # ------------------------------------------------------------------
    # Static validation / segments
    # ------------------------------------------------------------------

    def _install_plan(self, plan) -> None:
        """
        Wire an AllocationPlan into the runtime.

        The only structural change the federated path needs: all processors
        of one dedicated cluster SHARE a single ready-heap list object. The
        existing per-core scheduling loop then becomes work-conserving over
        the cluster for free - an idle cluster processor pops the next ready
        vertex regardless of which processor "owns" it.
        """

        for task_id, placement in plan.placements.items():

            if not math.isfinite(placement.offload_delay) or placement.offload_delay < 0:
                raise ValueError("offload delay must be finite and nonnegative")

            self._home_core[task_id] = placement.home_core

            if placement.execution_mode.value != "federated":
                continue

            shared: List[tuple] = []

            for core_id in placement.core_ids:
                if core_id not in self.core_states:
                    raise ValueError(
                        f"plan references unknown core {core_id}"
                    )
                self.core_states[core_id].ready_heap = shared

        for task in self.taskset.tasks:
            if task.id not in self._home_core:
                raise ValueError(
                    f"plan has no placement for task {task.id}"
                )

    def _validate_static_mapping(self) -> None:
        known_cores = set(self.core_states)
        known_resources = set(self.resources)

        for task in self.taskset.tasks:
            if not nx.is_directed_acyclic_graph(task.graph):
                raise ValueError(f"task {task.id} graph is not a DAG")

            for node in task.real_nodes():
                # With a plan, placement comes from the allocation, not from
                # a per-vertex HEFT binding; node.core_id stays None.
                if self.plan is None:
                    if node.core_id is None:
                        raise ValueError(
                            f"task {task.id} node {node.id} has no static core mapping"
                        )
                    if node.core_id not in known_cores:
                        raise ValueError(
                            f"task {task.id} node {node.id} references unknown core {node.core_id}"
                        )

                if node.segments:
                    segment_total = sum(s.length for s in node.segments)
                    if not math.isclose(
                        segment_total,
                        node.wcet,
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    ):
                        raise ValueError(
                            f"task {task.id} node {node.id}: segment total "
                            f"{segment_total} != WCET {node.wcet}"
                        )

                    for segment in node.segments:
                        rid = segment.resource_id
                        if rid is not None and rid not in known_resources:
                            raise ValueError(
                                f"task {task.id} node {node.id} uses unknown resource {rid}"
                            )

    def _runtime_segments(self, node) -> Tuple[Segment, ...]:
        # Compatibility adaptation: a hand-built node without explicit
        # resource sections is represented as one normal section.
        if node.segments:
            return tuple(node.segments)
        return (Segment(length=node.wcet, resource_id=None),)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _seed_release_events(self) -> None:
        if self.horizon <= EPS:
            return

        for task in self.taskset.tasks:
            job_index = 0
            while True:
                release = job_index * task.period
                if release >= self.horizon - EPS:
                    break
                self._push_event(
                    release,
                    EventKind.JOB_RELEASE,
                    (task.id, job_index),
                )
                job_index += 1

    def _push_event(self, time: float, kind: EventKind, payload) -> None:
        if time > self.horizon + EPS:
            return
        event = Event(
            time=float(time),
            sequence=next(self._sequence),
            kind=kind,
            payload=payload,
        )
        heapq.heappush(self._event_heap, event.heap_key())

    def _next_external_event_time(self) -> float:
        if not self._event_heap:
            return math.inf
        return float(self._event_heap[0][0])

    def _process_current_events(self) -> bool:
        changed = False
        while self._event_heap and self._event_heap[0][0] <= self.now + EPS:
            _, _, event = heapq.heappop(self._event_heap)
            if event.time < self.now - EPS:
                raise RuntimeError("late event encountered")

            changed = True
            if event.kind is EventKind.JOB_RELEASE:
                task_id, job_index = event.payload
                self._release_job(task_id, job_index)
            elif event.kind is EventKind.NODE_READY:
                task_id, job_index, node_id = event.payload
                self._make_node_ready(task_id, job_index, node_id)
            else:
                raise RuntimeError(f"unsupported event kind {event.kind}")

        return changed

    # ------------------------------------------------------------------
    # Job / DAG state
    # ------------------------------------------------------------------

    def _release_job(self, task_id: int, job_index: int) -> None:
        task = self.taskset.task(task_id)
        release = job_index * task.period
        deadline = release + task.deadline
        # One aggregate, non-CPU transfer delay per job; deadlines stay
        # relative to the original release. No per-vertex network charge.
        transfer = (
            self.plan.placements[task_id].offload_delay
            if self.plan is not None else 0.0
        )

        if self.plan is not None:
            # Sequential: the P-EDF partition. Federated: the cluster's
            # shared ready queue, reached through any of its processors.
            home_core = self._home_core[task_id]
        else:
            home_core = None

        instances: Dict[int, NodeInstance] = {}
        for node in task.real_nodes():
            core_id = home_core if home_core is not None else node.core_id
            assert core_id is not None
            instances[node.id] = NodeInstance(
                task=task,
                job_index=job_index,
                node_id=node.id,
                release_time=release,
                absolute_deadline=deadline,
                core_id=core_id,
                segments=self._runtime_segments(node),
            )

        job = JobState(
            task=task,
            job_index=job_index,
            release_time=release,
            absolute_deadline=deadline,
            nodes=instances,
        )
        self.jobs[(task_id, job_index)] = job

        if not instances:
            job.completion_time = self.now
            return

        for instance in instances.values():
            if not self._real_predecessor_ids(task, instance.node_id):
                self._schedule_ready_event(instance, release + transfer)

        self._trace(
            f"t={self.now:.3f}: release T{task_id} J{job_index} Dabs={deadline:.3f}"
        )

    def _real_predecessor_ids(self, task: Task, node_id: int) -> List[int]:
        return [
            pred_id
            for pred_id in task.graph.predecessors(node_id)
            if not task.nodes[pred_id].is_dummy
        ]

    def _schedule_ready_event(self, node: NodeInstance, ready_time: float) -> None:
        if node.ready_event_scheduled:
            return
        if node.status is NodeStatus.COMPLETED:
            return

        node.ready_event_scheduled = True
        node.ready_time = float(ready_time)
        self._push_event(
            ready_time,
            EventKind.NODE_READY,
            (node.task_id, node.job_index, node.node_id),
        )

    def _make_node_ready(self, task_id: int, job_index: int, node_id: int) -> None:
        job = self.jobs[(task_id, job_index)]
        node = job.nodes[node_id]
        if node.status is not NodeStatus.WAITING:
            return

        node.status = NodeStatus.READY
        node.ready_time = self.now
        self._push_ready(node)

        self._trace(
            f"t={self.now:.3f}: ready T{task_id} J{job_index} "
            f"V{node_id} on C{node.core_id}"
        )

    def _advance_segment(self, node: NodeInstance) -> bool:
        node.remaining_segment_work = 0.0
        node.segment_index += 1
        if node.segment_index >= len(node.segments):
            return False
        node.remaining_segment_work = node.segments[node.segment_index].length
        return True

    def _complete_node(self, node: NodeInstance) -> None:
        if node.held_resource is not None:
            raise RuntimeError("node completed while still holding a resource")
        if node.waiting_for_resource is not None:
            raise RuntimeError("node completed while waiting for a resource")

        node.segment_index = len(node.segments)
        node.remaining_segment_work = 0.0
        node.status = NodeStatus.COMPLETED
        node.completion_time = self.now
        node.current_core_id = None

        job = self.jobs[(node.task_id, node.job_index)]
        task = job.task

        self._trace(
            f"t={self.now:.3f}: complete T{node.task_id} J{node.job_index} V{node.node_id}"
        )

        for succ_id in task.graph.successors(node.node_id):
            succ_model = task.nodes[succ_id]
            if succ_model.is_dummy:
                continue

            succ = job.nodes[succ_id]
            delay = self._edge_delay(task, node.node_id, succ_id)
            succ.predecessor_arrivals[node.node_id] = self.now + delay

            pred_ids = self._real_predecessor_ids(task, succ_id)
            if len(succ.predecessor_arrivals) == len(pred_ids):
                ready_at = max(
                    succ.predecessor_arrivals.values(),
                    default=job.release_time,
                )
                self._schedule_ready_event(succ, ready_at)

        if job.completed_node_count == len(job.nodes):
            job.completion_time = self.now
            self._trace(
                f"t={self.now:.3f}: finish T{job.task_id} J{job.job_index}"
            )

    def _edge_delay(self, task: Task, pred_id: int, succ_id: int) -> float:
        if self.plan is not None:
            return 0.0  # Whole DAG resides on one execution server.
        # Communication remains tied to the frozen mapping.
        pred = task.nodes[pred_id]
        succ = task.nodes[succ_id]
        if pred.is_dummy or succ.is_dummy:
            return 0.0
        if pred.core_id == succ.core_id:
            return 0.0
        return task.comm_cost(pred_id, succ_id)

    # ------------------------------------------------------------------
    # MSRP
    # ------------------------------------------------------------------

    def _raise_system_ceiling(
        self,
        core_state: CoreState,
        node: NodeInstance,
        resource_id: int,
    ) -> None:
        if self.msrp is None:
            raise RuntimeError("MSRP metadata is not initialized")

        ceiling = self.msrp.ceiling(resource_id, node.core_id)
        core_state.ceiling_stack.append(
            (resource_id, core_state.system_ceiling, node)
        )
        core_state.system_ceiling = max(core_state.system_ceiling, ceiling)

    def _restore_system_ceiling(
        self,
        core_state: CoreState,
        node: NodeInstance,
        resource_id: int,
    ) -> None:
        if not core_state.ceiling_stack:
            raise RuntimeError("empty MSRP ceiling stack")
        rid, previous, owner = core_state.ceiling_stack.pop()
        if rid != resource_id or owner is not node:
            raise RuntimeError("MSRP ceiling restoration mismatch")
        core_state.system_ceiling = previous

    def _msrp_start_admissible(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> bool:
        """
        SRP admission applies before a job starts. Once execution has begun,
        SRP guarantees it is not subsequently blocked (it may be preempted),
        so a resumed vertex is admissible here.

        Treating one pinned DAG vertex instance as the local SRP scheduling
        entity is an explicit integration adaptation of the sequential-task
        rule.
        """
        if self.protocol != "msrp":
            return True
        if node.first_start_time is not None:
            return True

        assert self.msrp is not None
        level = self.msrp.task_preemption_level[node.task_id]
        return level > core_state.system_ceiling + EPS

    def _msrp_can_preempt(
        self,
        core_state: CoreState,
        candidate: NodeInstance,
    ) -> bool:
        if self.protocol != "msrp":
            return True

        running = core_state.running
        if running is None:
            return self._msrp_start_admissible(core_state, candidate)
        if running.status is NodeStatus.SPINNING:
            return False

        assert self.msrp is not None

        if (
            running.held_resource is not None
            and self.msrp.is_global(running.held_resource)
        ):
            return False

        level = self.msrp.task_preemption_level[candidate.task_id]
        return level > core_state.system_ceiling + EPS

    def _enter_msrp_segment(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        segment = node.current_segment
        if segment is None or not segment.is_critical:
            return

        resource_id = segment.resource_id
        assert resource_id is not None
        assert self.msrp is not None

        if node.held_resource == resource_id:
            return
        if node.held_resource is not None:
            raise RuntimeError("nested resource request encountered")

        resource = self.resources[resource_id]

        if self.msrp.is_local(resource_id):
            if not resource.free:
                raise RuntimeError("local MSRP resource was unexpectedly busy")
            resource.holder = node
            node.held_resource = resource_id
            self._raise_system_ceiling(core_state, node, resource_id)
            return

        if not self.msrp.is_global(resource_id):
            raise RuntimeError(
                f"resource {resource_id} is neither local nor global"
            )

        self._raise_system_ceiling(core_state, node, resource_id)

        if resource.free:
            resource.holder = node
            node.held_resource = resource_id
            return

        resource.wait_queue.append(node)
        node.waiting_for_resource = resource_id
        node.status = NodeStatus.SPINNING
        node.spin_started_at = self.now

        # Keep node installed on the core: busy-waiting consumes the core.
        self._close_execution_slice(core_state, stop_reason="spin")

        self._trace(
            f"t={self.now:.3f}: spin T{node.task_id} J{node.job_index} "
            f"V{node.node_id} for R{resource_id} on C{core_state.core.id}"
        )

    def _release_msrp_resource(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        resource_id = node.held_resource
        if resource_id is None:
            raise RuntimeError("critical section ended without a held resource")

        resource = self.resources[resource_id]
        if resource.holder is not node:
            raise RuntimeError("resource holder mismatch")

        node.held_resource = None

        if (
            self.msrp is not None
            and self.msrp.is_global(resource_id)
            and resource.wait_queue
        ):
            waiter = resource.wait_queue.popleft()
            resource.holder = waiter
            waiter.waiting_for_resource = None
            waiter.held_resource = resource_id

            if waiter.spin_started_at is None:
                raise RuntimeError("FIFO waiter has no spin start time")
            waiter.spin_time += self.now - waiter.spin_started_at
            waiter.spin_started_at = None
            waiter.status = NodeStatus.RUNNING

            waiter_core = self.core_states[waiter.core_id]
            if waiter_core.running is not waiter:
                raise RuntimeError("MSRP spinner lost its core")
            waiter_core.running_since = self.now

            self._trace(
                f"t={self.now:.3f}: grant R{resource_id} -> "
                f"T{waiter.task_id} J{waiter.job_index} V{waiter.node_id}"
            )
        else:
            resource.holder = None

        self._restore_system_ceiling(core_state, node, resource_id)

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------








    # ------------------------------------------------------------------
    # Ready queues
    # ------------------------------------------------------------------

    def _push_ready(self, node: NodeInstance) -> None:
        core_state = self.core_states[node.core_id]
        heapq.heappush(
            core_state.ready_heap,
            (node.priority, next(self._ready_sequence), node),
        )

    def _clean_ready_heap(self, core_state: CoreState) -> None:
        while core_state.ready_heap:
            _, _, node = core_state.ready_heap[0]
            if node.status is NodeStatus.READY:
                return
            heapq.heappop(core_state.ready_heap)

    def _peek_ready(
        self,
        core_state: CoreState,
        predicate: Optional[Callable[[NodeInstance], bool]] = None,
    ) -> Optional[NodeInstance]:
        self._clean_ready_heap(core_state)
        valid = [
            entry
            for entry in core_state.ready_heap
            if entry[2].status is NodeStatus.READY
            and (predicate is None or predicate(entry[2]))
        ]
        if not valid:
            return None
        return min(valid)[2]

    def _pop_ready(
        self,
        core_state: CoreState,
        predicate: Optional[Callable[[NodeInstance], bool]] = None,
    ) -> Optional[NodeInstance]:
        skipped = []
        selected = None

        while core_state.ready_heap:
            entry = heapq.heappop(core_state.ready_heap)
            node = entry[2]
            if node.status is not NodeStatus.READY:
                continue
            if predicate is not None and not predicate(node):
                skipped.append(entry)
                continue
            selected = node
            break

        for entry in skipped:
            heapq.heappush(core_state.ready_heap, entry)
        return selected

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------

    def _all_ready_lock_holders(self) -> List[NodeInstance]:
        holders = [
            node
            for job in self.jobs.values()
            for node in job.nodes.values()
            if node.status is NodeStatus.READY
            and node.held_resource is not None
        ]
        holders.sort(key=lambda n: n.priority)
        return holders





    def _remove_ready_entry(self, target: NodeInstance) -> None:
        # Lazy heaps normally discard stale entries. Here a holder may be
        # selected from another core/cluster, so mark it non-READY before the
        # eventual stale heap entry is encountered.
        if target.status is not NodeStatus.READY:
            raise RuntimeError("can remove only a READY node")
        # _dispatch changes the status immediately; no heap surgery needed.



    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------

    def _schedule_all_cores(self) -> bool:
        changed = False

        for core_id in sorted(self.core_states):
            core_state = self.core_states[core_id]

            if self.protocol == "msrp":
                pred = lambda n, cs=core_state: self._msrp_start_admissible(cs, n)
            else:
                pred = None

            if self.protocol in {"lpp", "adaptive"}:
                # [PAPER] HQ_i (ready lock holders) is served before RQ_i.
                # Adaptive reuses this rule verbatim: a suspended waiter that
                # has just been granted a lock must not sit behind ordinary
                # ready work while holding the resource.
                candidate = self._peek_ready(
                    core_state,
                    predicate=lambda n: n.held_resource is not None,
                )
                if candidate is None:
                    candidate = self._peek_ready(core_state, predicate=None)
                else:
                    pred = lambda n: n.held_resource is not None
            else:
                candidate = self._peek_ready(core_state, predicate=pred)

            if core_state.running is None:
                if candidate is not None:
                    node = self._pop_ready(core_state, predicate=pred)
                    assert node is not None
                    self._dispatch(core_state, node)
                    changed = True
                continue

            if candidate is None:
                continue

            if self.protocol == "fifo":
                can_preempt = (
                    should_preempt(core_state.running, candidate)
                    and self._fifo_can_preempt(core_state, candidate)
                )
            elif self.protocol == "adaptive":
                # A spinner is non-preemptible (FIFO rule) and a lock holder
                # is non-preemptible (both rules); otherwise LPP's rule.
                can_preempt = (
                    self._fifo_can_preempt(core_state, candidate)
                    and self._lpp_can_preempt(core_state, candidate)
                )

                # [PROJECT] COMPOSITION RULE: HQ holder > spinner > ready.
                #
                # Neither parent needs this. Under FIFO a granted waiter was
                # already spinning on its own core and resumes in place;
                # under LPP nobody spins, so a holder always finds a core.
                # Only the mix can park a granted holder in HQ_i behind a
                # non-preemptible spinner - the lock is then held but idle,
                # and every other waiter stalls behind it.
                #
                # So a spinner keeps its FIFO non-preemptibility against
                # ordinary work, but yields to a vertex that actually owns a
                # resource. The displaced spinner is DEMOTED to suspended:
                # it keeps its place and arrival stamp in the FIFO queue, so
                # grant order is untouched; only its waiting style changes.
                if (
                    not can_preempt
                    and candidate.held_resource is not None
                    and core_state.running is not None
                    and core_state.running.status is NodeStatus.SPINNING
                    and core_state.running.held_resource is None
                ):
                    self._adaptive_demote_spinner(core_state, candidate)
                    node = self._pop_ready(core_state, predicate=pred)
                    assert node is not None
                    self._dispatch(core_state, node)
                    changed = True
                    continue
            elif self.protocol == "lpp":
                can_preempt = self._lpp_can_preempt(core_state, candidate)
            else:
                can_preempt = (
                    should_preempt(core_state.running, candidate)
                    and self._msrp_can_preempt(core_state, candidate)
                )

            if not can_preempt:
                continue

            node = self._pop_ready(core_state, predicate=pred)
            assert node is not None

            old = core_state.running
            self._stop_running(core_state, stop_reason="preemption")
            old.status = NodeStatus.READY

            self._push_ready(old)
            self._dispatch(core_state, node)
            changed = True

        return changed

    def _dispatch(self, core_state: CoreState, node: NodeInstance) -> None:
        node.status = NodeStatus.RUNNING
        node.current_core_id = core_state.core.id

        if node.first_start_time is None:
            node.first_start_time = self.now

        if node.ready_wait_started_at is not None:
            node.ready_wait_time += self.now - node.ready_wait_started_at
            node.ready_wait_started_at = None

        core_state.running = node
        core_state.running_since = self.now

        self._enter_current_segment(core_state, node)

        if core_state.running is node:
            self._trace(
                f"t={self.now:.3f}: dispatch T{node.task_id} J{node.job_index} "
                f"V{node.node_id} -> C{core_state.core.id}"
            )

    def _enter_current_segment(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        if self.protocol == "msrp":
            self._enter_msrp_segment(core_state, node)
        elif self.protocol == "fifo":
            self._enter_fifo_segment(core_state, node)
        elif self.protocol == "adaptive":
            if self.adaptive_policy_version == "v2-cahl":
                self._enter_cahl_segment(core_state, node)
            else:
                self._enter_adaptive_segment(core_state, node)
        elif self.protocol == "lpp":
            self._enter_lpp_segment(core_state, node)

    # ------------------------------------------------------------------
    # FIFO spin locks (Dinh et al.)
    # ------------------------------------------------------------------

    def _enter_fifo_segment(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        """
        [PAPER] Dinh et al., Section 2:

          "Threads of a task must acquire the lock on a shared resource
           before accessing the resource. If the lock is already held by
           another thread, it must spin non-preemptively until its turn.
           Threads also run non-preemptively during critical sections."

        Every resource is global and protected by its own FIFO-ordered spin
        lock. There are no SRP ceilings and no local/global distinction -
        that is MSRP's model, not this one.

        A spinning vertex KEEPS its processor: spinning is busy-waiting, so
        the core is consumed and shows up as work blocking.
        """

        segment = node.current_segment

        if segment is None or not segment.is_critical:
            return

        resource_id = segment.resource_id
        assert resource_id is not None

        if node.held_resource == resource_id:
            return

        if node.held_resource is not None:
            raise RuntimeError(
                "nested critical section: Dinh's model assumes "
                "non-nested requests"
            )

        resource = self.resources[resource_id]

        if resource.free:
            resource.holder = node
            node.held_resource = resource_id
            return

        # FIFO order: append and busy-wait.
        resource.wait_queue.append(node)
        node.waiting_for_resource = resource_id
        node.status = NodeStatus.SPINNING
        node.spin_started_at = self.now

        # Keep the vertex installed on its core; the core is not released.
        self._close_execution_slice(core_state, stop_reason="spin")

        self._trace(
            f"t={self.now:.3f}: spin T{node.task_id} J{node.job_index} "
            f"V{node.node_id} for R{resource_id} on C{core_state.core.id}"
        )

    # ------------------------------------------------------------------
    # LPP - Limited Pending Protocol (Jiang et al.)
    # ------------------------------------------------------------------

    def _lpp_suspended_queue(
        self,
        task_id: int,
        resource_id: int,
    ) -> Deque[NodeInstance]:
        """SQ_i^q: per-task, per-resource suspended queue."""

        return self._lpp_suspended[(task_id, resource_id)]

    def _lpp_pending_count(
        self,
        task_id: int,
        resource_id: int,
    ) -> int:
        """
        [PAPER] Jiang et al., Section 3, the B rule:

          "At any time, for any tau_i and any l_q, the total number of
           vertices of tau_i in one of the following two states is at most
           B: (i) stored in PQ_q; (ii) holding l_q (either executing or in
           HQ_i)."
        """

        pending = self._lpp_pending[resource_id]
        holder = self.resources[resource_id].holder

        count = sum(
            1
            for waiter in pending
            if waiter.task_id == task_id
        )

        if holder is not None and holder.task_id == task_id:
            count += 1

        return count

    def _lpp_refill_pending(self, resource_id: int) -> None:
        """
        [PAPER] Rule 5: while a task has fewer than B vertices pending or
        holding l_q, move the head of its SQ_i^q into PQ_q.
        """

        for task in self.taskset.tasks:

            queue = self._lpp_suspended_queue(task.id, resource_id)

            while (
                queue
                and self._lpp_pending_count(task.id, resource_id)
                < self.lpp_b
            ):
                self._lpp_pending[resource_id].append(queue.popleft())

    def _lpp_grant_pending(self, resource_id: int) -> None:
        """
        [PAPER] Rule 6: the first vertex in PQ_q obtains l_q and moves to
        HQ_i as soon as l_q becomes available.
        """

        resource = self.resources[resource_id]
        pending = self._lpp_pending[resource_id]

        if not resource.free or not pending:
            return

        winner = pending.popleft()

        resource.holder = winner
        winner.held_resource = resource_id
        winner.waiting_for_resource = None

        if winner.suspend_started_at is not None:
            winner.suspend_time += self.now - winner.suspend_started_at
            winner.suspend_started_at = None

        if winner.status is NodeStatus.SUSPENDED:
            # Becomes a ready lock holder: enters HQ_i, not the processor.
            winner.status = NodeStatus.READY
            winner.ready_wait_started_at = self.now
            self._push_ready(winner)

        self._trace(
            f"t={self.now:.3f}: grant R{resource_id} -> "
            f"T{winner.task_id} J{winner.job_index} V{winner.node_id}"
        )

    def _enter_lpp_segment(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        """
        [PAPER] Jiang et al., Section 3:

          "When an executing vertex v of task tau_i requests a lock l_q:
           - if l_q is currently available, v immediately obtains l_q and
             continues to execute non-preemptively holding l_q;
           - if l_q is currently unavailable (held by other vertices), v is
             suspended on l_q and enqueued into SQ_i^q."

        Suspension RELEASES the processor - that is the whole difference
        from FIFO spinning, where the waiter keeps its core.
        """

        segment = node.current_segment

        if segment is None or not segment.is_critical:
            return

        resource_id = segment.resource_id
        assert resource_id is not None

        if node.held_resource == resource_id:
            return

        if node.held_resource is not None:
            raise RuntimeError(
                "nested critical section: LPP assumes non-nested requests"
            )

        resource = self.resources[resource_id]

        # A request may proceed immediately only if the lock is free AND the
        # task is still under its pending/holding budget B.
        if (
            resource.free
            and not self._lpp_pending[resource_id]
            and self._lpp_pending_count(node.task_id, resource_id)
            < self.lpp_b
        ):
            resource.holder = node
            node.held_resource = resource_id
            return

        # Otherwise suspend: enqueue into SQ_i^q and give up the processor.
        self._lpp_suspended_queue(node.task_id, resource_id).append(node)
        self._lpp_suspend_running(core_state, node, resource_id)

        self._lpp_refill_pending(resource_id)
        self._lpp_grant_pending(resource_id)

    def _charge_suspension_overhead(self, node: NodeInstance) -> float:
        """
        [PAPER-ALIGNED EXPERIMENTAL MODEL] Jiang et al.: L* = (1 + alpha) L.

        Charge alpha * L ONCE per suspension episode, so the critical
        section costs (1 + alpha) * L in total; see __init__. This is the
        whole round trip, not a per-switch charge.

        The cost is added to the request's remaining work, so it is paid in
        simulated processor time when the vertex finally runs its critical
        section. Only suspending requests pay it - a spinner keeps its core
        and never switches.
        """

        if self.suspension_alpha <= 0.0:
            return 0.0

        segment = node.current_segment

        if segment is None or not segment.is_critical:
            return 0.0

        amount = self.suspension_alpha * segment.length

        node.remaining_segment_work += amount
        self.suspension_overhead_time += amount
        self.suspension_events += 1

        return amount

    def _lpp_suspend_running(
        self,
        core_state: CoreState,
        node: NodeInstance,
        resource_id: int,
    ) -> None:

        if core_state.running is not node:
            raise RuntimeError("LPP can suspend only the running requester")

        self._charge_suspension_overhead(node)

        self._stop_running(core_state, stop_reason="suspension")

        node.status = NodeStatus.SUSPENDED
        node.waiting_for_resource = resource_id
        node.suspend_started_at = self.now

        self._trace(
            f"t={self.now:.3f}: suspend T{node.task_id} J{node.job_index} "
            f"V{node.node_id} for R{resource_id}"
        )

    def _release_lpp_resource(
        self,
        node: NodeInstance,
    ) -> None:
        """Release, then refill PQ_q from the SQ queues and grant the head."""

        resource_id = node.held_resource

        if resource_id is None:
            raise RuntimeError("LPP critical section ended without a lock")

        resource = self.resources[resource_id]

        if resource.holder is not node:
            raise RuntimeError("LPP holder mismatch")

        resource.holder = None
        node.held_resource = None

        self._lpp_refill_pending(resource_id)
        self._lpp_grant_pending(resource_id)

    def _lpp_can_preempt(
        self,
        core_state: CoreState,
        candidate: NodeInstance,
    ) -> bool:
        """
        [PAPER] "A vertex executes non-preemptively when holding a lock, and
        executes preemptively when not holding a lock. A vertex not holding
        a lock is only allowed to execute when HQ_i is empty. An executing
        vertex not holding a lock will be preempted by the first vertex in
        HQ_i."

        So: a running lock holder is never preempted; a running non-holder
        is preempted by a ready holder of the same task.
        """

        running = core_state.running

        if running is None:
            return True

        if running.held_resource is not None:
            return False

        # HQ_i beats RQ_i.
        if (
            candidate.held_resource is not None
            and candidate.task_id == running.task_id
        ):
            return True

        return candidate.held_resource is not None or should_preempt(
            running, candidate
        )

    # ------------------------------------------------------------------
    # Adaptive waiting policy
    # ------------------------------------------------------------------

    def _compute_cs_means(self) -> Dict[int, float]:
        """
        Mean critical-section length per resource.

        A static property of the workload, computed once at construction:
        it is the "expected critical section" the V2 rule multiplies by the
        number of requests ahead. Resources with no critical section get
        0.0 and are never consulted, because a request only reaches the
        rule by blocking on a resource it is itself using.
        """

        totals: Dict[int, float] = {}
        counts: Dict[int, int] = {}

        for task in self.taskset.tasks:
            for node in task.real_nodes():
                for segment in self._runtime_segments(node):
                    if not segment.is_critical:
                        continue
                    rid = segment.resource_id
                    totals[rid] = totals.get(rid, 0.0) + segment.length
                    counts[rid] = counts.get(rid, 0) + 1

        return {
            resource.id: (
                totals[resource.id] / counts[resource.id]
                if counts.get(resource.id)
                else 0.0
            )
            for resource in self.taskset.resources
        }

    # ------------------------------------------------------------------
    # [PROJECT - EXPERIMENTAL]
    # ADAPTIVE V2 - CONTENTION-AWARE HYBRID LOCK
    # ------------------------------------------------------------------

    def _enter_cahl_segment(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        """
        [PROJECT - EXPERIMENTAL] Adaptive V2 request path.

        One decision rule, applied per request. One FIFO queue per
        resource, holding spinners and suspenders together in arrival
        order. The waiting MODE is an attribute of the queue entry, so no
        second ordering structure exists on this path: LPP's SQ_i^q / PQ_q
        are not used and the B-limit is not applied.
        """

        segment = node.current_segment

        if segment is None or not segment.is_critical:
            return

        resource_id = segment.resource_id
        assert resource_id is not None

        if node.held_resource == resource_id:
            return

        if node.held_resource is not None:
            raise RuntimeError(
                "nested critical section: Adaptive V2 assumes non-nested "
                "requests"
            )

        resource = self.resources[resource_id]

        # LOCK FREE: acquire immediately, no decision is made or recorded.
        if resource.free:
            resource.holder = node
            node.held_resource = resource_id
            return

        # LOCK BUSY: measure the runtime state and decide ONCE.
        policy = self.adaptive_policy
        assert isinstance(policy, ContentionAwarePolicy)

        holder = resource.holder
        assert holder is not None

        ctx = DecisionContext(
            holder_remaining=max(0.0, holder.remaining_segment_work),
            number_ahead=len(resource.request_queue),
            mean_cs_length=self._cs_mean.get(resource_id, 0.0),
            cs_length=segment.length,
        )

        mode = policy.decide(ctx)

        decision = WaitDecision(
            time=self.now,
            task_id=node.task_id,
            job_index=node.job_index,
            node_id=node.node_id,
            resource_id=resource_id,
            waiting_tasks=ctx.number_ahead + 1,   # + the holder
            critical_section=ctx.cs_length,
            spin_cost=policy.spin_cost(ctx),
            suspend_cost=policy.suspend_cost(ctx),
            mode=mode,
            used_lpp_path=mode is WaitMode.SUSPEND,
            policy_version=ContentionAwarePolicy.VERSION,
            alpha=policy.alpha,
            segment_index=node.segment_index,
            number_ahead=ctx.number_ahead,
            holder_remaining=ctx.holder_remaining,
            mean_cs_length=ctx.mean_cs_length,
            estimated_wait=policy.estimated_wait(ctx),
        )
        self.adaptive_log.record(decision)
        self._adaptive_decision[id(node)] = len(self.adaptive_log.decisions) - 1

        # THE single ordering authority. Both modes enqueue here, and they
        # enqueue before anything else happens, so arrival order is fixed
        # by the act of arriving rather than by what was chosen.
        resource.request_queue.append(
            LockRequest(node=node, mode=mode, cs_length=ctx.cs_length)
        )
        node.waiting_for_resource = resource_id

        if mode is WaitMode.SPIN:
            # FIFO mechanics: keep the processor, busy-wait
            # non-preemptively (see _fifo_can_preempt).
            node.status = NodeStatus.SPINNING
            node.spin_started_at = self.now
            self._close_execution_slice(core_state, stop_reason="spin")

            self._trace(
                f"t={self.now:.3f}: V2 SPIN T{node.task_id} "
                f"J{node.job_index} V{node.node_id} for R{resource_id} "
                f"(spin={decision.spin_cost:.3f} < "
                f"suspend={decision.suspend_cost:.3f}, "
                f"ahead={ctx.number_ahead})"
            )
            return

        # LPP mechanics: charge alpha*L, give the processor back.
        self._cahl_suspend_running(core_state, node, resource_id)

        self._trace(
            f"t={self.now:.3f}: V2 SUSPEND T{node.task_id} "
            f"J{node.job_index} V{node.node_id} for R{resource_id} "
            f"(spin={decision.spin_cost:.3f} >= "
            f"suspend={decision.suspend_cost:.3f}, "
            f"ahead={ctx.number_ahead})"
        )

    def _cahl_suspend_running(
        self,
        core_state: CoreState,
        node: NodeInstance,
        resource_id: int,
    ) -> None:
        """
        Give up the processor, the LPP way.

        Identical in effect to _lpp_suspend_running; kept separate only so
        that the "charged exactly once per episode" invariant can be
        asserted on the V2 path without touching the LPP baseline.
        """

        if core_state.running is not node:
            raise RuntimeError("Adaptive V2 can suspend only the requester")

        if self._adaptive_charged.get(id(node)):
            raise RuntimeError(
                "suspension overhead charged twice for one waiting episode"
            )

        self._charge_suspension_overhead(node)
        self._adaptive_charged[id(node)] = True

        self._stop_running(core_state, stop_reason="suspension")

        node.status = NodeStatus.SUSPENDED
        node.waiting_for_resource = resource_id
        node.suspend_started_at = self.now

    def _release_cahl_resource(
        self,
        node: NodeInstance,
    ) -> None:
        """
        [PROJECT - EXPERIMENTAL] Adaptive V2 release.

        Grant is a plain popleft from the single queue, so grant order IS
        arrival order and no cross-queue comparison exists to get wrong.

        How the winner is woken depends on its ACTUAL runtime status, not
        on the mode it chose: a spinner that was forcibly demoted is now
        SUSPENDED and must be woken as a ready holder even though its
        recorded decision still says SPIN.
        """

        resource_id = node.held_resource

        if resource_id is None:
            raise RuntimeError(
                "Adaptive V2 critical section ended without a held resource"
            )

        resource = self.resources[resource_id]

        if resource.holder is not node:
            raise RuntimeError("Adaptive V2 resource holder mismatch")

        resource.holder = None
        node.held_resource = None
        self._adaptive_charged.pop(id(node), None)
        self._adaptive_decision.pop(id(node), None)

        if not resource.request_queue:
            return

        request = resource.request_queue.popleft()
        waiter = request.node

        resource.holder = waiter
        waiter.waiting_for_resource = None
        waiter.held_resource = resource_id

        if waiter.status is NodeStatus.SPINNING:
            # Never lost its processor: resume in place.
            if waiter.spin_started_at is None:
                raise RuntimeError("Adaptive V2 spinner has no spin start")

            waiter.spin_time += self.now - waiter.spin_started_at
            waiter.spin_started_at = None
            waiter.status = NodeStatus.RUNNING

            waiter_core = self.core_states[waiter.current_core_id]

            if waiter_core.running is not waiter:
                raise RuntimeError("Adaptive V2 spinner lost its core")

            waiter_core.running_since = self.now

        elif waiter.status is NodeStatus.SUSPENDED:
            # Gave up its processor (by decision, or by forced demotion).
            # It becomes a READY LOCK HOLDER and is dispatched through the
            # existing holder-priority path in _schedule_all_cores, ahead
            # of ordinary ready work.
            if waiter.suspend_started_at is not None:
                waiter.suspend_time += self.now - waiter.suspend_started_at
                waiter.suspend_started_at = None

            waiter.status = NodeStatus.READY
            waiter.ready_wait_started_at = self.now
            self._push_ready(waiter)

        else:
            raise RuntimeError(
                f"Adaptive V2 granted a waiter in status {waiter.status}"
            )

        self._trace(
            f"t={self.now:.3f}: V2 grant R{resource_id} -> "
            f"T{waiter.task_id} J{waiter.job_index} V{waiter.node_id} "
            f"({request.mode.value})"
        )

    # ------------------------------------------------------------------
    # Adaptive V1 request path (unchanged)
    # ------------------------------------------------------------------

    def _enter_adaptive_segment(
        self,
        core_state: CoreState,
        node: NodeInstance,
    ) -> None:
        """
        [PROJECT] Decide per request whether to spin or suspend.

        Ownership and ordering are untouched: every waiter joins the SAME
        FIFO queue that the pure spin protocol uses, so requests are granted
        in arrival order regardless of how each waiter chose to wait. Only
        what the waiter does with its processor differs, and that is
        recorded on the node so the release path knows how to wake it.
        """

        segment = node.current_segment

        if segment is None or not segment.is_critical:
            return

        resource_id = segment.resource_id
        assert resource_id is not None

        if node.held_resource == resource_id:
            return

        if node.held_resource is not None:
            raise RuntimeError(
                "nested critical section: the adaptive protocol assumes "
                "non-nested requests"
            )

        resource = self.resources[resource_id]

        if resource.free:
            resource.holder = node
            node.held_resource = resource_id
            return

        assert self.adaptive_policy is not None

        waiting = self._adaptive_queue_depth(resource_id)
        length = segment.length

        mode = self.adaptive_policy.decide(waiting, length)
        self._adaptive_arrival[id(node)] = self.now

        decision = WaitDecision(
            time=self.now,
            task_id=node.task_id,
            job_index=node.job_index,
            node_id=node.node_id,
            resource_id=resource_id,
            waiting_tasks=waiting,
            critical_section=length,
            spin_cost=self.adaptive_policy.spin_cost(waiting, length),
            suspend_cost=self.adaptive_policy.suspend_cost(length),
            mode=mode,
            used_lpp_path=mode is WaitMode.SUSPEND,
        )
        self.adaptive_log.record(decision)

        if mode is WaitMode.SPIN:
            # ---- FIFO path: busy-wait in the spin queue, core retained.
            resource.wait_queue.append(node)
            node.waiting_for_resource = resource_id
            node.status = NodeStatus.SPINNING
            node.spin_started_at = self.now
            self._close_execution_slice(core_state, stop_reason="spin")
            self._trace(
                f"t={self.now:.3f}: adaptive SPIN T{node.task_id} "
                f"J{node.job_index} V{node.node_id} for R{resource_id}"
            )
            return

        # ---- LPP path: SQ_i^q -> PQ_q under the B-limit, core released.
        # This is exactly what _enter_lpp_segment does; reusing the same
        # helpers rather than reimplementing them is what makes the two
        # protocols semantically equivalent on this branch.
        self._lpp_suspended_queue(node.task_id, resource_id).append(node)
        self._lpp_suspend_running(core_state, node, resource_id)

        before = len(self._lpp_pending[resource_id])
        self._lpp_refill_pending(resource_id)

        if len(self._lpp_pending[resource_id]) == before:
            # The B-limit kept this request in SQ_i^q instead of promoting it.
            self._adaptive_b_limited += 1
            self.adaptive_log.decisions[-1] = replace(
                self.adaptive_log.decisions[-1], b_limited=True
            )

        self._lpp_grant_pending(resource_id)

        self._trace(
            f"t={self.now:.3f}: adaptive SUSPEND T{node.task_id} "
            f"J{node.job_index} V{node.node_id} for R{resource_id}"
        )

    def _adaptive_queue_depth(self, resource_id: int) -> int:
        """
        How many critical sections must complete before a request arriving
        NOW is granted this resource.

        DIAGNOSTIC ONLY under the final Adaptive V1. V1 is an overhead-aware
        static selector and ignores this value entirely; it is computed so
        that WaitDecision.waiting_tasks stays populated and contention
        remains observable in the decision log. It does not influence any
        scheduling decision.

        It was the decision input of the rejected V2 prototype, where the
        original implementation was
        ``len(resource.wait_queue) + 1``, which counted only the SPINNERS
        plus the holder. Under the adaptive protocol waiters are split
        across two structures - spinners sit in resource.wait_queue while
        suspended waiters sit in LPP's SQ_i^q and PQ_q - so that count
        silently ignored every suspended waiter. Measured on Baseline B it
        undercounted true contention on 21% of requests, capped the rule's
        input at 3 where the real depth reached 16, and would have flipped
        7% of decisions. It was also self-limiting: each request that
        suspended LEFT wait_queue, shortening the queue seen by the next
        arrival and biasing it toward spinning.

        All four components are counted:

            1                    the current holder
            + spinners           resource.wait_queue
            + SQ waiters         self._lpp_suspended[(task, resource)]
            + PQ waiters         self._lpp_pending[resource]

        A request deciding right now is the newest arrival, so everything
        already outstanding was queued before it and, under FIFO arrival
        order, is granted before it. The count is therefore the number of
        critical sections it must wait through - exactly the quantity
        Cost_spin = waiting_tasks * L is meant to express.

        Approximate in one respect: LPP's B-limit refills PQ_q per task, so
        the PQ ordering need not be global arrival order. That shifts who
        goes first, not how many go first, which is what this count is for.

        Both dicts are pre-populated for every (task, resource) pair, so
        reading them creates no entries and mutates nothing.
        """

        resource = self.resources[resource_id]

        depth = 1 if resource.holder is not None else 0
        depth += len(resource.wait_queue)
        depth += len(self._lpp_pending[resource_id])
        depth += sum(
            len(self._lpp_suspended[(task.id, resource_id)])
            for task in self.taskset.tasks
        )

        return depth

    def _adaptive_demote_spinner(
        self,
        core_state: CoreState,
        holder: NodeInstance,
    ) -> None:
        """
        Free a core held by a spinner so a lock holder can run.

        The spinner stays exactly where it is in the resource's FIFO queue,
        with its original arrival stamp, so ordering is unchanged. What
        changes is only how it waits: it stops burning the processor and
        waits the LPP way instead.
        """

        node = core_state.running

        if node is None or node.status is not NodeStatus.SPINNING:
            raise RuntimeError("expected a spinning vertex to demote")

        if node.spin_started_at is None:
            raise RuntimeError("spinner has no spin start time")

        node.spin_time += self.now - node.spin_started_at
        node.spin_started_at = None

        self._stop_running(core_state, stop_reason="holder_priority")

        node.status = NodeStatus.SUSPENDED
        node.suspend_started_at = self.now

        # A displaced spinner switches off its core, so it pays the same
        # suspension cost as any other suspending request. It is charged
        # here for the FIRST time: a request that already suspended by
        # decision is not running and so can never be demoted.
        if self._adaptive_charged.get(id(node)):
            raise RuntimeError(
                "suspension overhead charged twice for one waiting episode"
            )

        self._charge_suspension_overhead(node)
        self._adaptive_charged[id(node)] = True

        self._adaptive_demotions += 1

        # A forced demotion is a CORRECTNESS mechanism, not an adaptive
        # decision: it is counted apart from the decision log, and the
        # original decision keeps saying SPIN because that is what the
        # policy chose. The queue entry - and therefore the FIFO position -
        # is not touched at all.
        self.adaptive_log.record_demotion()

        index = self._adaptive_decision.get(id(node))

        if index is not None:
            self.adaptive_log.decisions[index] = replace(
                self.adaptive_log.decisions[index], forced_demotion=True
            )

        self._trace(
            f"t={self.now:.3f}: HQ priority - holder T{holder.task_id} "
            f"J{holder.job_index} V{holder.node_id} (R{holder.held_resource}) "
            f"displaces spinner T{node.task_id} J{node.job_index} "
            f"V{node.node_id} on C{core_state.core.id}"
        )

    def _release_adaptive_resource(
        self,
        node: NodeInstance,
    ) -> None:
        """
        Grant the lock, honouring arrival order across BOTH waiting styles.

        Spinners live in the FIFO queue and suspended waiters in LPP's
        SQ/PQ, so the release path compares the two heads and serves the
        earlier arrival. Each winner is then woken the way it chose to
        wait: a spinner resumes on the core it never gave up, a suspended
        waiter goes through LPP's own grant, which makes it a lock holder in
        HQ_i rather than an ordinary ready vertex.
        """

        resource_id = node.held_resource

        if resource_id is None:
            raise RuntimeError(
                "adaptive critical section ended without a held resource"
            )

        resource = self.resources[resource_id]

        if resource.holder is not node:
            raise RuntimeError("adaptive resource holder mismatch")

        resource.holder = None
        node.held_resource = None

        # Refill PQ_q first so the suspended head is visible for comparison.
        self._lpp_refill_pending(resource_id)

        spinner = resource.wait_queue[0] if resource.wait_queue else None
        pending = self._lpp_pending[resource_id]
        suspended = pending[0] if pending else None

        if spinner is None and suspended is None:
            return

        take_spinner = suspended is None or (
            spinner is not None
            and self._adaptive_arrival.get(id(spinner), 0.0)
            <= self._adaptive_arrival.get(id(suspended), 0.0)
        )

        if not take_spinner:
            # LPP grant: holder enters HQ_i with holder priority.
            self._lpp_grant_pending(resource_id)
            return

        waiter = resource.wait_queue.popleft()
        resource.holder = waiter
        waiter.waiting_for_resource = None
        waiter.held_resource = resource_id

        if waiter.status is NodeStatus.SUSPENDED:
            # A spinner that was demoted to make room for a holder. It never
            # lost its queue position, and it is woken the LPP way: it
            # becomes a ready lock holder in HQ_i, not ordinary ready work.
            if waiter.suspend_started_at is not None:
                waiter.suspend_time += self.now - waiter.suspend_started_at
                waiter.suspend_started_at = None

            waiter.status = NodeStatus.READY
            waiter.ready_wait_started_at = self.now
            self._push_ready(waiter)

        else:
            if waiter.spin_started_at is None:
                raise RuntimeError("adaptive spinner has no spin start time")

            waiter.spin_time += self.now - waiter.spin_started_at
            waiter.spin_started_at = None
            waiter.status = NodeStatus.RUNNING

            waiter_core = self.core_states[waiter.current_core_id]

            if waiter_core.running is not waiter:
                raise RuntimeError("adaptive spinner lost its core")

            waiter_core.running_since = self.now

        self._trace(
            f"t={self.now:.3f}: grant R{resource_id} -> "
            f"T{waiter.task_id} J{waiter.job_index} V{waiter.node_id}"
        )

    def _release_fifo_resource(
        self,
        node: NodeInstance,
    ) -> None:
        """Hand the lock to the FIFO head, which stops spinning at once."""

        resource_id = node.held_resource

        if resource_id is None:
            raise RuntimeError(
                "critical section ended without a held resource"
            )

        resource = self.resources[resource_id]

        if resource.holder is not node:
            raise RuntimeError("resource holder mismatch")

        node.held_resource = None

        if not resource.wait_queue:
            resource.holder = None
            return

        waiter = resource.wait_queue.popleft()
        resource.holder = waiter
        waiter.waiting_for_resource = None
        waiter.held_resource = resource_id

        if waiter.spin_started_at is None:
            raise RuntimeError("FIFO waiter has no spin start time")

        waiter.spin_time += self.now - waiter.spin_started_at
        waiter.spin_started_at = None
        waiter.status = NodeStatus.RUNNING

        # The spinner never gave up its processor, so it resumes in place.
        waiter_core = self.core_states[waiter.current_core_id]

        if waiter_core.running is not waiter:
            raise RuntimeError("FIFO spinner lost its core")

        waiter_core.running_since = self.now

        self._trace(
            f"t={self.now:.3f}: grant R{resource_id} -> "
            f"T{waiter.task_id} J{waiter.job_index} V{waiter.node_id}"
        )

    def _fifo_can_preempt(
        self,
        core_state: CoreState,
        candidate: NodeInstance,
    ) -> bool:
        """
        [PAPER] Spinning and critical sections are non-preemptive; outside
        them a vertex is preemptible.
        """

        running = core_state.running

        if running is None:
            return True

        if running.status is NodeStatus.SPINNING:
            return False

        if running.held_resource is not None:
            return False

        return True

    def _close_execution_slice(
        self,
        core_state: CoreState,
        stop_reason: str,
    ) -> None:
        node = core_state.running
        if node is None:
            return

        start = core_state.running_since
        if start is not None and self.now > start + EPS:
            self._slices.append(
                ExecutionSlice(
                    core_id=core_state.core.id,
                    task_id=node.task_id,
                    job_index=node.job_index,
                    node_id=node.node_id,
                    start=start,
                    finish=self.now,
                    stop_reason=stop_reason,
                )
            )
        core_state.running_since = None

    def _stop_running(
        self,
        core_state: CoreState,
        stop_reason: str,
    ) -> Optional[NodeInstance]:
        node = core_state.running
        if node is None:
            return None

        self._close_execution_slice(core_state, stop_reason)
        core_state.running = None
        core_state.running_since = None
        node.current_core_id = None
        return node

    # ------------------------------------------------------------------
    # Time progression / segment boundaries
    # ------------------------------------------------------------------

    def _next_segment_boundary_time(self) -> float:
        result = math.inf

        for core_state in self.core_states.values():
            node = core_state.running
            if node is None or node.status is NodeStatus.SPINNING:
                continue

            execution_time = core_state.core.exec_time(
                max(node.remaining_segment_work, 0.0)
            )
            result = min(result, self.now + execution_time)

        return result

    def _advance_to(self, new_time: float) -> None:
        dt = new_time - self.now
        if dt < -EPS:
            raise RuntimeError("cannot advance backwards")
        if dt <= EPS:
            self.now = new_time
            return

        for core_state in self.core_states.values():
            node = core_state.running
            if node is None or node.status is NodeStatus.SPINNING:
                continue

            work_done = dt * core_state.core.speed
            node.remaining_segment_work = max(
                0.0,
                node.remaining_segment_work - work_done,
            )

        self.now = new_time

    def _advance_finished_running_segments(self) -> bool:
        changed = False

        for core_id in sorted(self.core_states):
            core_state = self.core_states[core_id]
            node = core_state.running

            if node is None or node.status is NodeStatus.SPINNING:
                continue

            while node.remaining_segment_work <= EPS:
                changed = True
                finished_segment = node.current_segment

                if (
                    finished_segment is not None
                    and finished_segment.is_critical
                ):
                    if self.protocol == "msrp":
                        self._release_msrp_resource(core_state, node)
                    elif self.protocol == "fifo":
                        self._release_fifo_resource(node)
                    elif self.protocol == "adaptive":
                        if self.adaptive_policy_version == "v2-cahl":
                            self._release_cahl_resource(node)
                        else:
                            self._release_adaptive_resource(node)
                    elif self.protocol == "lpp":
                        self._release_lpp_resource(node)

                has_more = self._advance_segment(node)

                if not has_more:
                    self._stop_running(core_state, stop_reason="completion")
                    self._complete_node(node)
                    break

                self._enter_current_segment(core_state, node)

                if node.status in {NodeStatus.SPINNING, NodeStatus.SUSPENDED}:
                    break

        return changed

    def _settle_current_time(self) -> None:
        """Resolve all zero-duration actions occurring at self.now."""
        while True:
            changed = False

            if self._advance_finished_running_segments():
                changed = True
            if self._process_current_events():
                changed = True
            if self._schedule_all_cores():
                changed = True

            has_zero_running_segment = any(
                core_state.running is not None
                and core_state.running.status is not NodeStatus.SPINNING
                and core_state.running.remaining_segment_work <= EPS
                for core_state in self.core_states.values()
            )
            has_current_event = bool(
                self._event_heap
                and self._event_heap[0][0] <= self.now + EPS
            )

            if not has_zero_running_segment and not has_current_event:
                # Dispatching a requester can immediately
                # suspend it and free the same core again at this timestamp.
                # Iterate until that zero-time scheduling cascade is stable.
                if self.protocol in {"fifo", "lpp", "adaptive"} and changed:
                    continue
                break

            if not changed and (has_zero_running_segment or has_current_event):
                raise RuntimeError("could not settle current simulation time")

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _close_running_slices(self, stop_reason: str) -> None:
        for core_id in sorted(self.core_states):
            core_state = self.core_states[core_id]
            node = core_state.running
            if node is None:
                continue

            if node.status is NodeStatus.SPINNING and node.spin_started_at is not None:
                node.spin_time += self.now - node.spin_started_at
                node.spin_started_at = self.now

            self._stop_running(core_state, stop_reason=stop_reason)

    def _close_open_wait_intervals(self) -> None:
        for job in self.jobs.values():
            for node in job.nodes.values():
                if node.suspend_started_at is not None:
                    node.suspend_time += self.now - node.suspend_started_at
                    node.suspend_started_at = self.now
                if node.ready_wait_started_at is not None:
                    node.ready_wait_time += self.now - node.ready_wait_started_at
                    node.ready_wait_started_at = self.now

    def _build_result(self) -> SimulationResult:
        results: List[JobResult] = []

        for key in sorted(self.jobs):
            job = self.jobs[key]
            completion = job.completion_time

            if completion is not None:
                missed: Optional[bool] = (
                    completion > job.absolute_deadline + EPS
                )
            elif job.absolute_deadline <= self.horizon + EPS:
                missed = True
            else:
                missed = None

            results.append(
                JobResult(
                    task_id=job.task_id,
                    job_index=job.job_index,
                    release_time=job.release_time,
                    absolute_deadline=job.absolute_deadline,
                    completion_time=completion,
                    deadline_missed=missed,
                )
            )

        nodes = [
            node
            for job in self.jobs.values()
            for node in job.nodes.values()
        ]

        return SimulationResult(
            adaptive=self.adaptive_log,
            suspension_overhead=self.suspension_overhead_time,
            suspension_events=self.suspension_events,
            horizon=self.horizon,
            jobs=results,
            slices=list(self._slices),
            spin_time=sum(node.spin_time for node in nodes),
            suspend_time=sum(node.suspend_time for node in nodes),
            ready_wait_time=sum(node.ready_wait_time for node in nodes),
        )

    def _trace(self, message: str) -> None:
        if self.trace:
            print(message)


def simulate_taskset(
    taskset: TaskSet,
    horizon: Optional[float] = None,
    trace: bool = False,
    protocol: str = "none",
    allocation: Optional[object] = None,
    plan: Optional[object] = None,
    lpp_b: int = 1,
    adaptive_context_switch: float = 1.0,
    adaptive_resume: Optional[float] = None,
    adaptive_policy_version: str = "v1",
    suspension_alpha: float = 0.0,
) -> SimulationResult:
    return Simulator(
        taskset=taskset,
        horizon=horizon,
        trace=trace,
        protocol=protocol,
        allocation=allocation,
        plan=plan,
        lpp_b=lpp_b,
        adaptive_context_switch=adaptive_context_switch,
        adaptive_resume=adaptive_resume,
        adaptive_policy_version=adaptive_policy_version,
        suspension_alpha=suspension_alpha,
    ).run()
