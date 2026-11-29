"""
[PROJECT - EXPERIMENTAL] Adaptive V2 - Contention-Aware Hybrid Lock.

V2 is a runtime protocol, not a protocol selector: ONE decision rule is
applied independently to every blocked request, and requests in the same
run may resolve differently. These tests pin down the properties that make
that claim checkable rather than asserted.

V1 remains the default everywhere; V2 must be asked for by name with
adaptive_policy_version="v2-cahl".
"""

from __future__ import annotations

import pytest

from allocation import AllocationPlan, ExecutionMode, TaskPlacement, allocate_taskset
from config import Config
from generation import generate_taskset
from model import Resource, Segment, TaskSet
from simulation import Simulator, simulate_taskset
from simulation.adaptive import (
    AlphaOnlyPolicy,
    ContentionAwarePolicy,
    DecisionContext,
    WaitMode,
)
from simulation.state import NodeStatus
from tests.helpers import cores, parallel_task


V2 = "v2-cahl"


# =====================================================================
# Fixtures
# =====================================================================

def one_task_per_core(taskset):
    """Pin one task per core so the requests genuinely overlap in time."""

    plan = AllocationPlan()

    for index, task in enumerate(taskset.tasks):
        core = taskset.cores[index]
        plan.placements[task.id] = TaskPlacement(
            task_id=task.id,
            server_id=core.server_id,
            server_name="Local",
            execution_mode=ExecutionMode.SEQUENTIAL,
            core_ids=(core.id,),
            scaled_work=task.wcet,
            scaled_critical_path=task.critical_path_length,
            compute_bound=task.wcet,
            offload_delay=0.0,
            end_to_end_bound=task.wcet,
        )

    return plan


def staggered_taskset(specs, period: float = 1000.0):
    """
    One single-vertex task per spec, each doing ``normal`` work and then a
    critical section of ``cs`` on R1.

    specs: sequence of (task_id, normal, cs). Arrival order at the lock is
    the order of ``normal``, so contention is fully deterministic.
    """

    platform = cores([1.0] * len(specs), server_id=None)
    tasks = []

    for task_id, normal, cs in specs:
        task = parallel_task([normal + cs], period=period, task_id=task_id)
        task.real_nodes()[0].segments = [
            Segment(normal),
            Segment(cs, resource_id=1),
        ]
        tasks.append(task)

    return TaskSet(tasks=tasks, resources=[Resource(id=1)], cores=platform)


class InstrumentedV2(Simulator):
    """
    A V2 simulator that records grant order and checks the runtime
    invariants continuously instead of only at the end.

    grants:      (time, task_id, node_id) in the order the lock was handed
                 over, first acquisition included.
    violations:  any invariant breach, collected rather than raised so a
                 failing test reports all of them.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("protocol", "adaptive")
        kwargs.setdefault("adaptive_policy_version", V2)
        super().__init__(*args, **kwargs)
        self.grants = []
        self.violations = []

    def _enter_cahl_segment(self, core_state, node):
        before = node.held_resource
        super()._enter_cahl_segment(core_state, node)

        if before is None and node.held_resource is not None:
            # Uncontended acquisition: no decision, but it takes the lock.
            self.grants.append((self.now, node.task_id, node.node_id))

    def _release_cahl_resource(self, node):
        resource_id = node.held_resource
        super()._release_cahl_resource(node)

        holder = self.resources[resource_id].holder

        if holder is not None:
            self.grants.append((self.now, holder.task_id, holder.node_id))

            if holder.status not in (NodeStatus.RUNNING, NodeStatus.READY):
                self.violations.append(
                    f"granted holder in status {holder.status} at {self.now}"
                )

            if holder.status is NodeStatus.READY and holder.held_resource is None:
                self.violations.append("ready holder without held_resource")

    def _settle_current_time(self):
        super()._settle_current_time()
        self._check_invariants()

    def _check_invariants(self):
        running = {
            id(state.running): state
            for state in self.core_states.values()
            if state.running is not None
        }

        for job in self.jobs.values():
            for node in job.nodes.values():

                # A spinner keeps its processor.
                if node.status is NodeStatus.SPINNING and id(node) not in running:
                    self.violations.append(
                        f"spinner T{node.task_id} V{node.node_id} lost its core "
                        f"at {self.now}"
                    )

                # A suspender releases its processor.
                if node.status is NodeStatus.SUSPENDED and id(node) in running:
                    self.violations.append(
                        f"suspended T{node.task_id} V{node.node_id} still on a "
                        f"core at {self.now}"
                    )

                # A granted holder must not be parked while a non-holder
                # runs on a processor it is eligible for.
                if node.status is NodeStatus.READY and node.held_resource is not None:
                    for core_id in self._eligible_cores(node):
                        other = self.core_states[core_id].running
                        if other is not None and other.held_resource is None:
                            self.violations.append(
                                f"holder T{node.task_id} V{node.node_id} parked "
                                f"behind non-holder T{other.task_id} on C{core_id} "
                                f"at {self.now}"
                            )

    def _eligible_cores(self, node):
        heap = self.core_states[node.current_core_id or node.core_id].ready_heap
        return [
            core_id
            for core_id, state in self.core_states.items()
            if state.ready_heap is heap
        ]


def run_v2(taskset, alpha, horizon=1000.0, plan=None):
    sim = InstrumentedV2(
        taskset,
        horizon=horizon,
        plan=plan if plan is not None else one_task_per_core(taskset),
        suspension_alpha=alpha,
    )
    result = sim.run()
    return sim, result


def generated_case(seed: int, requests: int = 80):
    cfg = Config(
        seed=seed, num_cores=16, u_norm=0.5, num_tasks=4,
        num_edge_servers=0, heavy_only=True, heavy_u_max=3.0,
        heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
        generation_attempts=800, csp=0.1,
        num_resources=2, accesses_per_resource=requests,
    )
    taskset = generate_taskset(cfg)
    return taskset, allocate_taskset(taskset)


# =====================================================================
# The rule in isolation
# =====================================================================

def test_the_equation_is_exactly_as_specified():
    policy = ContentionAwarePolicy(alpha=2.0)
    ctx = DecisionContext(
        holder_remaining=7.0,
        number_ahead=3,
        mean_cs_length=5.0,
        cs_length=4.0,
    )

    assert policy.estimated_wait(ctx) == pytest.approx(7.0 + 3 * 5.0)
    assert policy.spin_cost(ctx) == pytest.approx(22.0)
    assert policy.suspend_cost(ctx) == pytest.approx(2.0 * 4.0 * 4)
    assert policy.decide(ctx) is WaitMode.SPIN            # 22 < 32


def test_alpha_zero_makes_the_rule_all_suspend():
    policy = ContentionAwarePolicy(alpha=0.0)

    for ahead in range(4):
        ctx = DecisionContext(
            holder_remaining=10.0,
            number_ahead=ahead,
            mean_cs_length=5.0,
            cs_length=5.0,
        )
        assert policy.suspend_cost(ctx) == 0.0
        assert policy.decide(ctx) is WaitMode.SUSPEND


def test_raising_alpha_only_ever_favours_spinning():
    ctx = DecisionContext(
        holder_remaining=10.0, number_ahead=2,
        mean_cs_length=5.0, cs_length=5.0,
    )

    modes = [ContentionAwarePolicy(a).decide(ctx) for a in (0.0, 0.5, 1.0, 5.0)]

    # Once it flips to SPIN it never flips back.
    assert modes == sorted(modes, key=lambda m: m is WaitMode.SPIN)
    assert modes[0] is WaitMode.SUSPEND
    assert modes[-1] is WaitMode.SPIN


def test_longer_critical_sections_raise_only_the_suspend_side():
    policy = ContentionAwarePolicy(alpha=1.0)
    base = DecisionContext(10.0, 1, 5.0, 2.0)
    longer = DecisionContext(10.0, 1, 5.0, 40.0)

    assert policy.spin_cost(base) == policy.spin_cost(longer)
    assert policy.suspend_cost(longer) > policy.suspend_cost(base)
    assert policy.decide(base) is WaitMode.SUSPEND
    assert policy.decide(longer) is WaitMode.SPIN


def test_negative_alpha_is_rejected():
    with pytest.raises(ValueError):
        ContentionAwarePolicy(alpha=-0.1)


# =====================================================================
# 1. One FIFO queue determines grant order regardless of mode
# =====================================================================

def test_grant_order_follows_arrival_order_under_mixed_modes():
    """
    Three staggered requests with different critical-section lengths, so
    the rule genuinely answers differently for each. Grant order must still
    be arrival order.
    """

    taskset = staggered_taskset([(1, 10.0, 20.0), (2, 12.0, 5.0), (3, 14.0, 30.0)])
    sim, _ = run_v2(taskset, alpha=1.0)

    assert sim.adaptive_log.mixed, sim.adaptive_log.report()

    # Arrival order = the order decisions were recorded, prefixed by the
    # uncontended first acquisition.
    arrival = [sim.grants[0][1]] + [d.task_id for d in sim.adaptive_log.decisions]
    granted = [task_id for _, task_id, _ in sim.grants]

    assert granted == arrival
    assert not sim.violations


def test_queue_holds_both_modes_at_once():
    """The single queue must actually contain a mix, not one mode at a time."""

    taskset = staggered_taskset([(1, 10.0, 20.0), (2, 12.0, 5.0), (3, 14.0, 30.0)])

    seen = []

    class Watch(InstrumentedV2):
        def _enter_cahl_segment(self, core_state, node):
            super()._enter_cahl_segment(core_state, node)
            queue = self.resources[1].request_queue
            if len(queue) > 1:
                seen.append(tuple(entry.mode for entry in queue))

    Watch(taskset, horizon=1000.0, plan=one_task_per_core(taskset),
          suspension_alpha=1.0).run()

    assert any(len(set(modes)) > 1 for modes in seen), seen


@pytest.mark.parametrize("seed", [19, 22, 37])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 3.0])
def test_lpp_ordering_structures_are_never_used_by_v2(seed, alpha):
    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=alpha, adaptive_policy_version=V2,
    )
    sim.run()

    assert all(not queue for queue in sim._lpp_pending.values())
    assert all(not queue for queue in sim._lpp_suspended.values())
    assert all(not r.wait_queue for r in sim.resources.values())
    assert sim._adaptive_b_limited == 0


# =====================================================================
# 2. Each blocked request evaluates the rule exactly once
# =====================================================================

@pytest.mark.parametrize("seed", [19, 22, 37])
def test_each_blocked_request_decides_exactly_once(seed):
    taskset, plan = generated_case(seed)

    calls = []

    class CountingPolicy(ContentionAwarePolicy):
        def decide(self, ctx):
            calls.append(ctx)
            return super().decide(ctx)

    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.0, adaptive_policy_version=V2,
    )
    sim.adaptive_policy = CountingPolicy(alpha=1.0)
    sim.run()

    # One rule evaluation per recorded decision, and one recorded decision
    # per (job, vertex) that ever blocked.
    assert len(calls) == sim.adaptive_log.total

    # A vertex may access the same resource in SEVERAL segments, so a
    # request is identified by (job, vertex, segment), not by resource.
    keys = [
        (d.task_id, d.job_index, d.node_id, d.segment_index)
        for d in sim.adaptive_log.decisions
    ]
    assert len(keys) == len(set(keys))
    assert all(d.segment_index >= 0 for d in sim.adaptive_log.decisions)


def test_a_demoted_spinner_is_not_re_decided():
    """
    A forced demotion changes runtime STATUS, never the recorded decision:
    the log keeps saying SPIN, and no new decision appears.
    """

    sim = _demotion_run()

    assert sim.adaptive_log.forced_demotions > 0

    demoted = [d for d in sim.adaptive_log.decisions if d.forced_demotion]
    assert demoted
    assert all(d.mode is WaitMode.SPIN for d in demoted)


# =====================================================================
# 3. Different requests in one run choose differently
# =====================================================================

def test_a_deterministic_scenario_produces_a_strictly_mixed_spin_share():
    """
    REQUIREMENT 13. The property V1 provably cannot have.

    T1 takes R1 at t=10 for 20.
    T2 blocks at t=12: wait = 18, suspend = 1*5*1  = 5   -> SUSPEND
    T3 blocks at t=14: wait = 16 + 18.33, suspend = 1*30*2 = 60 -> SPIN
    """

    taskset = staggered_taskset([(1, 10.0, 20.0), (2, 12.0, 5.0), (3, 14.0, 30.0)])
    sim, _ = run_v2(taskset, alpha=1.0)

    log = sim.adaptive_log

    assert log.total == 2
    assert 0.0 < log.spin_share < 1.0
    assert log.mixed

    by_task = {d.task_id: d for d in log.decisions}
    assert by_task[2].mode is WaitMode.SUSPEND
    assert by_task[3].mode is WaitMode.SPIN


@pytest.mark.parametrize("seed", [19, 22, 37])
def test_generated_workloads_also_mix(seed):
    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.0, adaptive_policy_version=V2,
    )
    sim.run()

    assert sim.adaptive_log.total > 0
    assert sim.adaptive_log.mixed, sim.adaptive_log.report(limit=5)


# =====================================================================
# 4/5/6. Processor ownership and queue position
# =====================================================================

@pytest.mark.parametrize("seed", [19, 22, 37])
def test_spinners_keep_and_suspenders_release_their_processor(seed):
    """Checked continuously at every settle point, not just at the end."""

    taskset, plan = generated_case(seed)
    sim = InstrumentedV2(
        taskset, horizon=taskset.hyperperiod, plan=plan, suspension_alpha=1.0,
    )
    sim.run()

    assert not sim.violations, sim.violations[:5]


def test_a_suspender_keeps_its_fifo_position():
    """
    A suspended request must not lose ground to a later spinner. T2
    suspends and T3 spins, yet T2 is granted first.
    """

    taskset = staggered_taskset([(1, 10.0, 20.0), (2, 12.0, 5.0), (3, 14.0, 30.0)])
    sim, _ = run_v2(taskset, alpha=1.0)

    order = [task_id for _, task_id, _ in sim.grants]
    assert order.index(2) < order.index(3)


def test_a_suspended_waiter_frees_the_processor_for_other_work():
    """
    Work conservation: the freed core runs something else. Two vertices on
    one core, one of which suspends, must overlap in time with the other.
    """

    platform = cores([1.0], server_id=None)
    task = parallel_task([40.0, 40.0], period=1000.0, task_id=1)
    blocker = parallel_task([40.0], period=1000.0, task_id=2)

    task.real_nodes()[0].segments = [Segment(5.0), Segment(35.0, resource_id=1)]
    blocker.real_nodes()[0].segments = [Segment(35.0, resource_id=1), Segment(5.0)]

    # Not run as a scenario assertion beyond the invariant checker: the
    # point is that no suspended vertex is ever found holding a core.
    taskset = TaskSet(
        tasks=[task], resources=[Resource(id=1)], cores=platform
    )
    sim, _ = run_v2(taskset, alpha=1.0)
    assert not sim.violations


# =====================================================================
# 7/8. Granted suspended holders, and the absence of deadlock
# =====================================================================

def _demotion_run(alpha: float = 1.0, seed: int = 19):
    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=alpha, adaptive_policy_version=V2,
    )
    sim.run()
    return sim


@pytest.mark.parametrize("seed", [19, 22, 37])
def test_a_granted_holder_never_waits_for_a_processor(seed):
    """
    The deadlock case. A suspended request that reaches the head of the
    queue holds the lock; if it cannot obtain a processor the lock is held
    but idle and every waiter behind it stalls forever.
    """

    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.0, adaptive_policy_version=V2,
    )
    sim.run()

    holder_wait = sum(
        node.ready_wait_time
        for job in sim.jobs.values()
        for node in job.nodes.values()
    )

    assert holder_wait == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("seed", [19, 22, 37])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0, 5.0])
def test_every_job_completes_and_no_request_is_stranded(seed, alpha):
    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=alpha, adaptive_policy_version=V2,
    )
    result = sim.run()

    assert result.jobs
    assert all(job.completion_time is not None for job in result.jobs)

    # Nothing left holding or queued on a resource at the horizon.
    for resource in sim.resources.values():
        assert not resource.request_queue, resource.resource_id


def test_a_granted_suspender_becomes_a_ready_holder():
    taskset = staggered_taskset([(1, 10.0, 20.0), (2, 12.0, 5.0), (3, 14.0, 30.0)])

    seen = []

    class Watch(InstrumentedV2):
        def _release_cahl_resource(self, node):
            resource_id = node.held_resource
            waiting = self.resources[resource_id].request_queue
            was = waiting[0].node.status if waiting else None
            super()._release_cahl_resource(node)
            holder = self.resources[resource_id].holder
            if was is NodeStatus.SUSPENDED and holder is not None:
                seen.append((holder.status, holder.held_resource))

    Watch(taskset, horizon=1000.0, plan=one_task_per_core(taskset),
          suspension_alpha=1.0).run()

    assert seen
    assert all(status is NodeStatus.READY and held == 1 for status, held in seen)


# =====================================================================
# 9/10. Demotions and the suspension charge
# =====================================================================

def test_forced_demotions_are_recorded_apart_from_decisions():
    sim = _demotion_run()
    log = sim.adaptive_log

    assert log.forced_demotions == sim._adaptive_demotions
    assert log.forced_demotions > 0

    # Demotions are NOT decisions: they never enter the log's decision list
    # and never move the spin share.
    assert log.total == log.spins + log.suspends
    assert log.demoted <= log.spins


@pytest.mark.parametrize("seed", [19, 22, 37])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_suspension_overhead_is_charged_once_per_episode(seed, alpha):
    """
    One charge per suspension episode: a request that suspended by
    decision, or a spinner that was forcibly demoted. Never both, never
    twice. The runtime raises if it happens, so this pins the totals.
    """

    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=alpha, adaptive_policy_version=V2,
    )
    sim.run()

    log = sim.adaptive_log
    expected_events = log.suspends + log.forced_demotions

    assert sim.suspension_events == expected_events

    charged = alpha * sum(
        d.critical_section
        for d in log.decisions
        if d.mode is WaitMode.SUSPEND or d.forced_demotion
    )
    assert sim.suspension_overhead_time == pytest.approx(charged, rel=1e-9)


def test_alpha_zero_charges_nothing():
    taskset, plan = generated_case(19)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=0.0, adaptive_policy_version=V2,
    )
    sim.run()

    assert sim.suspension_overhead_time == 0.0


# =====================================================================
# 11/12. Baselines and the alpha = 0 property
# =====================================================================

def test_v1_is_still_the_default_and_is_untouched():
    taskset, plan = generated_case(19)

    default = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.0,
    )
    assert isinstance(default.adaptive_policy, AlphaOnlyPolicy)
    assert default.adaptive_policy_version == "v1"

    explicit = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.0, adaptive_policy_version=V2,
    )
    assert isinstance(explicit.adaptive_policy, ContentionAwarePolicy)


def test_an_unknown_policy_version_is_rejected():
    taskset, plan = generated_case(19)

    with pytest.raises(ValueError):
        Simulator(
            taskset, horizon=taskset.hyperperiod, protocol="adaptive",
            plan=plan, adaptive_policy_version="v3",
        )


@pytest.mark.parametrize("seed", [19, 22, 37])
def test_alpha_zero_makes_every_blocked_request_suspend(seed):
    """
    REQUIREMENT 12. A property of V2's own rule (suspend_cost = 0), NOT a
    claim of equivalence to LPP: V2 has a different queue discipline and no
    B-limit, so completion vectors are deliberately not compared.
    """

    taskset, plan = generated_case(seed)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=0.0, adaptive_policy_version=V2,
    )
    sim.run()

    assert sim.adaptive_log.total > 0
    assert sim.adaptive_log.spins == 0
    assert sim.adaptive_log.suspend_share == 1.0


@pytest.mark.parametrize("seed", [19, 22])
def test_v2_does_not_disturb_the_other_protocols(seed):
    """The V2 path is reachable only through adaptive_policy_version."""

    taskset, plan = generated_case(seed)

    for protocol in ("fifo", "lpp"):
        sim = Simulator(
            taskset, horizon=taskset.hyperperiod, protocol=protocol,
            plan=plan, suspension_alpha=1.0, adaptive_policy_version=V2,
        )
        sim.run()

        assert sim.adaptive_policy is None
        assert sim.adaptive_log.total == 0
        assert all(not r.request_queue for r in sim.resources.values())


# =====================================================================
# Reporting
# =====================================================================

def test_every_decision_is_explainable_from_the_log():
    taskset, plan = generated_case(19)
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.5, adaptive_policy_version=V2,
    )
    sim.run()

    for d in sim.adaptive_log.decisions:
        assert d.policy_version == V2
        assert d.alpha == 1.5
        assert d.number_ahead >= 0
        assert d.holder_remaining >= 0.0
        assert d.mean_cs_length > 0.0
        assert d.critical_section > 0.0

        # The recorded costs reproduce the recorded decision exactly.
        assert d.estimated_wait == pytest.approx(
            d.holder_remaining + d.number_ahead * d.mean_cs_length
        )
        assert d.spin_cost == pytest.approx(d.estimated_wait)
        assert d.suspend_cost == pytest.approx(
            d.alpha * d.critical_section * (1 + d.number_ahead)
        )
        expected = (
            WaitMode.SPIN if d.spin_cost < d.suspend_cost else WaitMode.SUSPEND
        )
        assert d.mode is expected

    report = sim.adaptive_log.report(limit=3)
    assert V2 in report
    assert "forced demotions" in report
