"""
Adaptive waiting policy: spin or suspend.

    FINAL POLICY: ARLP = ContentionAwarePolicy (legacy name V2 / CAHL).
    Compatibility default: Adaptive V1 (AlphaOnlyPolicy).

Adaptive V1 is an overhead-aware STATIC PROTOCOL SELECTOR:

    alpha <= 0.8  ->  LPP  / SUSPEND
    alpha >  0.8  ->  FIFO / SPIN

It selects one parent protocol for the whole run from the suspension
overhead ratio alpha. It is NOT queue-depth aware and does NOT adapt per
request; every blocked request in a run resolves the same way.

[PAPER-INFORMED, NOT A THEOREM] The 0.8 threshold is taken from Jiang et
al.'s overhead-sensitivity experiment, in which the suspension-based
method falls below the spin-based method for alpha above roughly 0.8 under
THEIR baseline. It is imported as a baseline constant. It is NOT derived
from this project's cost equations and NOT fitted to this project's
measured crossover, which lies earlier (between alpha = 0.5 and 0.6).

[PROJECT] The adaptive protocol is a contribution of this project. FIFO
spin (Dinh et al.) and LPP suspension (Jiang et al.) are its parent
mechanisms. It has no published blocking analysis and must never be
presented as paper-proven.

Only the WAITING BEHAVIOUR is selected. Everything else is unchanged:

  * resource ownership is the same (one holder, mutual exclusion);
  * requests are granted in FIFO arrival order, exactly as under both
    parent protocols;
  * critical sections execute non-preemptively;
  * there is no lock migration and no change to resource semantics.

ADAPTIVE V2 - CONTENTION-AWARE HYBRID LOCK (CAHL)

[PROJECT - EXPERIMENTAL] ContentionAwarePolicy, further down this file, is
a different kind of object: a genuine runtime protocol. One global decision
rule is applied independently to every blocked request, so requests in the
same run may resolve differently and the spin share can take any value
between 0 and 1. It is selected explicitly with
adaptive_policy_version="v2-cahl"; V1 remains the default so no existing
experiment changes meaning.

An earlier queue-depth prototype (also once called "V2") was explored and
rejected; it is retained at the bottom of this file under a clearly marked
EXPERIMENTAL section and is never constructed by the runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List
class WaitMode(str, Enum):
    """What a blocked vertex does while it waits."""

    SPIN = "spin"          # keep the processor, like FIFO
    SUSPEND = "suspend"    # release the processor, like LPP

@dataclass(frozen=True)
class WaitDecision:
    """One recorded decision, for diagnostics and validation."""

    time: float
    task_id: int
    job_index: int
    node_id: int
    resource_id: int

    waiting_tasks: int
    critical_section: float

    spin_cost: float
    suspend_cost: float
    mode: WaitMode

    # Proof that the two parent mechanisms are actually being combined.
    used_lpp_path: bool = False   # went through SQ -> PQ -> HQ (holder priority)
    b_limited: bool = False       # the B-limit held this request back in SQ

    # ---- [PROJECT - EXPERIMENTAL] Adaptive V2 diagnostics -------------
    # Populated only on the V2 (Contention-Aware Hybrid Lock) path so that
    # every decision is explainable from the log alone. V1 leaves them at
    # their defaults; nothing in V1 reads them.
    policy_version: str = "v1"
    alpha: float = 0.0
    segment_index: int = -1        # WHICH request of this vertex: a vertex
                                   # may access the same resource in several
                                   # segments, so (task, job, node, resource)
                                   # does not identify a request on its own.
    number_ahead: int = 0          # requests already in the resource queue
    holder_remaining: float = 0.0  # remaining CS work of the holder
    mean_cs_length: float = 0.0    # mean CS length on this resource
    estimated_wait: float = 0.0    # holder_remaining + ahead * mean_cs
    forced_demotion: bool = False  # a SPIN request was later demoted

    def describe(self) -> str:
        if self.policy_version == "v1":
            return (
                f"t={self.time:8.2f}  R{self.resource_id}  "
                f"T{self.task_id} J{self.job_index} V{self.node_id}  "
                f"waiting={self.waiting_tasks:<3} "
                f"cs={self.critical_section:7.2f}  "
                f"spin={self.spin_cost:8.2f} vs "
                f"suspend={self.suspend_cost:8.2f}  "
                f"-> {self.mode.value.upper()}"
                + ("  [LPP HQ]" if self.used_lpp_path else "  [FIFO spin]")
                + ("  [B-limited]" if self.b_limited else "")
            )

        return (
            f"t={self.time:8.2f}  R{self.resource_id}  "
            f"T{self.task_id} J{self.job_index} V{self.node_id}  "
            f"ahead={self.number_ahead:<3} "
            f"cs={self.critical_section:7.2f} "
            f"hold_rem={self.holder_remaining:7.2f} "
            f"mean_cs={self.mean_cs_length:6.2f} "
            f"wait={self.estimated_wait:8.2f}  "
            f"spin={self.spin_cost:8.2f} vs "
            f"suspend={self.suspend_cost:8.2f}  "
            f"-> {self.mode.value.upper()}"
            + ("  [demoted]" if self.forced_demotion else "")
        )

class AlphaOnlyPolicy:
    """
    ADAPTIVE V1 - LEGACY STATIC BASELINE.

    An overhead-aware STATIC PROTOCOL SELECTOR. Decides from the
    suspension overhead ratio alpha alone; not queue-depth aware, not
    per-request contention-adaptive.

    [PROJECT] The adaptive protocol is a project contribution. FIFO spin
    (Dinh) and LPP suspension (Jiang) are its parents; this composition
    rule has no published blocking analysis.

    ADAPTIVE V1 = OVERHEAD-ONLY STATIC SELECTOR.

    ----------------------------------------------------------------
    THE RULE
    ----------------------------------------------------------------
        if alpha <= ALPHA_THRESHOLD:  SUSPEND   (behave as LPP)
        else:                         SPIN      (behave as FIFO)

    with ALPHA_THRESHOLD = 0.8.

    ----------------------------------------------------------------
    WHERE 0.8 COMES FROM, AND WHAT IT IS NOT
    ----------------------------------------------------------------
    [PAPER-INFORMED, NOT A THEOREM] Jiang et al.'s overhead-sensitivity
    experiment reports the suspension-based method falling below the
    spin-based method at high alpha, around alpha > 0.8, under THEIR
    experimental baseline. 0.8 is adopted here as a paper-informed
    baseline threshold for this project's own baseline.

    It is explicitly NOT:
      * a universal theorem,
      * a value derived from the cost equations below,
      * a value fitted to this project's measurements.

    It is a constant imported from another paper's experimental setting,
    and it should be revisited whenever the baseline changes. Under this
    project's Baseline B the FIFO/LPP crossover was measured at alpha
    ~ 0.55, so 0.8 is late for THIS workload - that discrepancy is a
    result to report, not something to tune away.

    ----------------------------------------------------------------
    RELATION TO THE EARLIER COST-DERIVED VARIANT
    ----------------------------------------------------------------
    An earlier V1 substituted waiting_tasks = 1 into V2's comparison,

        Cost_spin = 1 * L  <=  alpha * L   =>   SPIN iff alpha >= 1

    which put the switch at 1.0. That was internally derived but is
    superseded here by the paper-informed 0.8. spin_cost() and
    suspend_cost() below still report those quantities because they are
    recorded on every WaitDecision, but they NO LONGER DETERMINE the
    decision - decide() consults the threshold directly.

    ----------------------------------------------------------------
    CONSEQUENCE, STATED UP FRONT
    ----------------------------------------------------------------
    alpha is a single global constant, so EVERY request evaluates the
    same predicate and reaches the same answer. V1 therefore cannot mix
    modes within a run: the spin share is always exactly 0% or 100%.

    In other words V1 is not adaptive at run time - it is a STATIC
    SELECTOR between its two parents:

        alpha <= 0.8  ->  always suspend  ->  behaves as pure LPP
        alpha >  0.8  ->  always spin     ->  behaves as pure FIFO

    That is a property of removing the only per-request input, not a
    defect of this implementation, and it is the baseline against which
    V2's queue-depth awareness should later be judged.

    alpha = 0 keeps the required backward compatibility: suspension is
    free, the rule never spins, and the protocol reproduces LPP exactly.
    """

    # [PAPER-INFORMED] Jiang et al.'s overhead sensitivity: suspension
    # falls below spinning for alpha above roughly this value, under
    # their baseline. A baseline constant, not a theorem.
    ALPHA_THRESHOLD = 0.8

    def __init__(self, alpha: float) -> None:

        if alpha < 0:
            raise ValueError("alpha must be >= 0")

        self.alpha = alpha

    def suspend_cost(self, critical_section: float) -> float:
        """alpha * L - unchanged from V2 and from the runtime charge.

        Reported on every WaitDecision for diagnostics. Does NOT drive
        the decision under V1; see decide().
        """

        return self.alpha * critical_section

    def spin_cost(
        self,
        waiting_tasks: int,
        critical_section: float,
    ) -> float:
        """
        L, i.e. the wait for the current holder alone.

        waiting_tasks is accepted so the call site and the decision log
        keep one signature across V1 and V2, but V1 IGNORES it. That is
        the whole difference between the two versions.

        Reported for diagnostics only; does NOT drive the decision.
        """

        return critical_section

    def decide(
        self,
        waiting_tasks: int,
        critical_section: float,
    ) -> WaitMode:
        """
        [PAPER-INFORMED] Static selector on alpha alone.

        Both arguments are ignored: waiting_tasks because V1 carries no
        queue-depth awareness, and critical_section because the threshold
        is on the dimensionless ratio alpha, not on any absolute time.
        """

        if self.alpha <= self.ALPHA_THRESHOLD:
            return WaitMode.SUSPEND

        return WaitMode.SPIN

@dataclass
class AdaptiveLog:
    """Every decision the policy made during one simulation."""

    decisions: List[WaitDecision] = field(default_factory=list)

    # [PROJECT - EXPERIMENTAL] Forced spinner demotions are a CORRECTNESS
    # mechanism (a granted holder must not stall behind a non-preemptible
    # spinner), NOT adaptive decisions. They are counted separately and are
    # never added to ``decisions``, so spin_share stays a pure measure of
    # what the policy chose.
    forced_demotions: int = 0

    def record(self, decision: WaitDecision) -> None:
        self.decisions.append(decision)

    def record_demotion(self) -> None:
        self.forced_demotions += 1

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def spins(self) -> int:
        return sum(
            1 for d in self.decisions if d.mode is WaitMode.SPIN
        )

    @property
    def suspends(self) -> int:
        return sum(
            1 for d in self.decisions if d.mode is WaitMode.SUSPEND
        )

    @property
    def spin_share(self) -> float:
        return self.spins / self.total if self.total else float("nan")

    @property
    def suspend_share(self) -> float:
        return self.suspends / self.total if self.total else float("nan")

    @property
    def lpp_path_used(self) -> int:
        return sum(1 for d in self.decisions if d.used_lpp_path)

    @property
    def b_limited(self) -> int:
        return sum(1 for d in self.decisions if d.b_limited)

    @property
    def mixed(self) -> bool:
        """True iff BOTH modes were chosen in this run.

        The machine-checkable statement of "genuinely runtime-adaptive":
        V1 can never make this true, because a single global predicate on
        alpha gives every request the same answer.
        """

        return self.spins > 0 and self.suspends > 0

    @property
    def demoted(self) -> int:
        """Decisions whose SPIN request was later forcibly demoted."""

        return sum(1 for d in self.decisions if d.forced_demotion)

    def report(self, limit: int = 20) -> str:
        lines = [
            f"adaptive decisions: {self.total} "
            f"({self.spins} spin, {self.suspends} suspend)"
        ]

        if self.total:
            version = self.decisions[0].policy_version
            alpha = self.decisions[0].alpha

            if version == "v1":
                lines.append(
                    f"  spin {self.spin_share*100:.1f}%  "
                    f"suspend {self.suspend_share*100:.1f}%  "
                    f"(LPP HQ path {self.lpp_path_used}, "
                    f"B-limited {self.b_limited})"
                )
            else:
                lines.append(
                    f"  policy {version}  alpha={alpha:.3f}  "
                    f"spin {self.spin_share*100:.1f}%  "
                    f"suspend {self.suspend_share*100:.1f}%  "
                    f"mixed={self.mixed}"
                )
                lines.append(
                    f"  forced demotions {self.forced_demotions} "
                    f"(not decisions; {self.demoted} decisions affected)"
                )

        for decision in self.decisions[:limit]:
            lines.append("  " + decision.describe())

        if self.total > limit:
            lines.append(f"  ... {self.total - limit} more")

        return "\n".join(lines)

# =====================================================================
# [PROJECT - EXPERIMENTAL]
# ADAPTIVE V2 - CONTENTION-AWARE HYBRID LOCK (CAHL)
#
# A runtime adaptive synchronisation protocol, NOT a protocol selector.
# One global decision rule, applied independently to every blocked
# request, so different requests in the same run may resolve differently.
#
# Selected explicitly with adaptive_policy_version="v2-cahl". V1 remains
# the default; no existing experiment changes semantics.
# =====================================================================


@dataclass(frozen=True)
class DecisionContext:
    """Everything the V2 rule is allowed to look at.

    Deliberately small: four runtime quantities plus alpha. No history, no
    prediction, no tuning parameters.

    All lengths are UNIT-SPEED WORK, the same unit the simulator uses for
    ``remaining_segment_work`` and ``Segment.length``, so the two sides of
    the comparison are commensurable.
    """

    holder_remaining: float   # remaining CS work of the current holder
    number_ahead: int         # requests already in this resource's queue
    mean_cs_length: float     # mean CS length on this resource (static)
    cs_length: float          # the blocked request's own CS length


class ContentionAwarePolicy:
    """
    [PROJECT - EXPERIMENTAL] ADAPTIVE V2 - Contention-Aware Hybrid Lock.

    THE RULE, evaluated once per blocked request:

        estimated_wait = holder_remaining + number_ahead * mean_cs_length
        spin_cost      = estimated_wait
        suspend_cost   = alpha * cs_length * (1 + number_ahead)

        SPIN     if spin_cost < suspend_cost
        SUSPEND  otherwise

    WHAT EACH SIDE MEANS

    spin_cost is the processor time this request would burn busy-waiting:
    it must wait out the holder's REMAINING critical section plus one
    expected critical section for every request already queued ahead of
    it. Spinning keeps the processor, so that time is unavailable to any
    other vertex.

    suspend_cost is what suspending costs in the simulator's own currency.
    alpha * cs_length is exactly the charge the runtime applies to a
    suspended request (Jiang's L* = (1 + alpha) L, one episode, whole round
    trip). The (1 + number_ahead) factor is a CONTENTION-SCALED PENALTY: the
    charge is paid while the lock is held, so under contention it lengthens
    lock-holding and hence blocking for others as well.

    [PROJECT - EXPERIMENTAL] The (1 + number_ahead) factor is a transparent
    heuristic proxy, NOT an exact analytical blocking quantity and NOT a
    theorem. The whole rule is a heuristic. Its purpose is to make the
    waiting decision depend on BOTH the platform suspension cost (alpha)
    and the actual runtime contention, and to make every decision
    explainable from the recorded inputs.

    PROPERTIES THAT FOLLOW DIRECTLY FROM THE FORM

      * alpha = 0 makes suspend_cost 0, and spin_cost >= 0, so the strict
        comparison never fires: V2 becomes ALL-SUSPEND. That is a property
        of this protocol, not a claim of equivalence to LPP - V2 has a
        different queue discipline and no B-limit.
      * Larger alpha raises suspend_cost only, so spinning becomes more
        attractive.
      * number_ahead appears on BOTH sides, so deep queues do not
        mechanically force suspension. This is the specific failure of the
        rejected queue-depth prototype below, whose rule suspended exactly
        when suspending was most damaging.
      * cs_length appears only in suspend_cost, so a long critical section
        (large absolute overhead, inflicted inside the lock) leans towards
        spinning and a short one towards suspending.
    """

    VERSION = "v2-cahl"

    def __init__(self, alpha: float) -> None:

        if alpha < 0:
            raise ValueError("alpha must be >= 0")

        self.alpha = alpha

    def estimated_wait(self, ctx: DecisionContext) -> float:
        """How long this request expects to wait before it is granted."""

        return (
            ctx.holder_remaining
            + ctx.number_ahead * ctx.mean_cs_length
        )

    def spin_cost(self, ctx: DecisionContext) -> float:
        """Processor time burned busy-waiting = the whole expected wait."""

        return self.estimated_wait(ctx)

    def suspend_cost(self, ctx: DecisionContext) -> float:
        """alpha * L, scaled by a simple contention penalty."""

        return self.alpha * ctx.cs_length * (1 + ctx.number_ahead)

    def decide(self, ctx: DecisionContext) -> WaitMode:

        if self.spin_cost(ctx) < self.suspend_cost(ctx):
            return WaitMode.SPIN

        return WaitMode.SUSPEND


# =====================================================================
# EXPERIMENTAL / NOT USED IN FINAL THESIS
# REJECTED PROTOTYPE (historically called "V2"; superseded by the
# Contention-Aware Hybrid Lock above, which is the real Adaptive V2)
#
# Kept for reproducibility of the exploratory study. Nothing below is
# reachable from the runtime: Simulator constructs AlphaOnlyPolicy (V1)
# directly, and no final experiment script imports this class.
# =====================================================================

class CostBasedPolicy:
    """
    REJECTED QUEUE-DEPTH PROTOTYPE. NOT USED IN THE THESIS.

    Historically called "Adaptive V2". It is NOT the Contention-Aware
    Hybrid Lock (ContentionAwarePolicy) that now carries that name; it
    is the earlier rule that CAHL replaces.

    Retained for reproducibility of the exploratory study only. The
    runtime never constructs this class; Simulator always builds
    AlphaOnlyPolicy (V1).

    WHY IT WAS REJECTED. Two measured results, both on Baseline B at 100
    task sets:

      * For alpha < 1 the rule is INERT. waiting_tasks is an integer >= 1
        (a blocked request always has the holder ahead of it), so
        "SPIN iff waiting_tasks <= alpha" can never fire and V2
        degenerates to pure LPP. Measured spin share 0.0% at every
        alpha <= 0.9, identical to V1 and to LPP throughout.
      * For alpha >= 1 the rule is ACTIVE and HARMFUL. V2 scored 33-70
        where V1 scored 89, because each suspension adds alpha * L INSIDE
        the critical section and so lengthens blocking for every request
        queued behind it. The rule suspends when the queue is deep, which
        is exactly when suspending is most damaging to others.

    The limitation is the cost model, not the contention measurement: the
    queue-depth input was corrected first (holder + spinners + SQ + PQ)
    and V2 still lost to V1 at every alpha.

    [PAPER-ALIGNED EXPERIMENTAL MODEL] Jiang et al.: L* = (1 + alpha) L

        Cost_spin    = waiting_tasks * critical_section_length
        Cost_suspend = alpha         * critical_section_length

        spin  if Cost_spin <= Cost_suspend
        else suspend

    Cost_spin is the processor time this vertex would burn busy-waiting: it
    must wait for every request queued ahead of it, each holding the lock
    for up to one critical section.

    Cost_suspend is exactly what the SIMULATOR charges a suspending request
    under Jiang's abstraction: one suspension episode inflates the critical
    section from L to (1 + alpha) * L, so the extra cost is alpha * L (see
    Simulator.__init__). It is charged once for the whole round trip, not
    once to suspend and again to resume. Both sides of the comparison are
    therefore the same quantity, in the same units, on the same convention
    the runtime bills.

    alpha is a dimensionless ratio from Jiang's analytical model, NOT a
    measured physical context-switch latency.

    Note the consequence: L appears on both sides and cancels, so the rule
    reduces to

        spin  iff  waiting_tasks <= alpha

    The break-even therefore depends on the observed queue depth and the
    overhead ratio alone, not on how long the critical section happens to
    be. At alpha = 0 suspension is free and the rule never spins, which is
    exactly LPP; as alpha grows the rule tolerates deeper queues before
    giving up its processor.
    """

    def __init__(self, alpha: float) -> None:

        if alpha < 0:
            raise ValueError("alpha must be >= 0")

        self.alpha = alpha

    def suspend_cost(self, critical_section: float) -> float:
        """alpha * L: the whole suspension episode, charged once.

        Mirrors Simulator._charge_suspension_overhead exactly, so the
        decision and the bill use one convention.
        """

        return self.alpha * critical_section

    def spin_cost(
        self,
        waiting_tasks: int,
        critical_section: float,
    ) -> float:
        return waiting_tasks * critical_section

    def decide(
        self,
        waiting_tasks: int,
        critical_section: float,
    ) -> WaitMode:

        if (
            self.spin_cost(waiting_tasks, critical_section)
            <= self.suspend_cost(critical_section)
        ):
            return WaitMode.SPIN

        return WaitMode.SUSPEND
