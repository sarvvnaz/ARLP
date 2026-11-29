# Adaptive V2 — Contention-Aware Hybrid Lock (CAHL)

STATUS: IMPLEMENTED, opt-in, validation in progress.
Selected with `adaptive_policy_version="v2-cahl"`; V1 remains the default.

[PROJECT — EXPERIMENTAL] This protocol is a contribution of this project. The
decision rule is a transparent heuristic, NOT a theorem, and it has no
published blocking analysis. FIFO spin (Dinh et al.) and LPP suspension
(Jiang et al.) are reused only as low-level implementation mechanisms.

---------------------------------------------------------------------------
## 1. What it is
---------------------------------------------------------------------------

V2 is ONE protocol with one queue, one grant order, one decision rule and two
possible waiting behaviours. It is not "FIFO sometimes, LPP sometimes".

Adaptive V1 (`AlphaOnlyPolicy`) evaluates `alpha <= 0.8`, a global constant,
so every request in a run reaches the same answer and the spin share is
always exactly 0% or 100%. It is a configuration-time selector. V2 applies
its rule to each blocked request against the runtime state that request
actually sees, so requests in the same run resolve differently.

### The rule

Evaluated once, only when a request finds the lock busy:

```
estimated_wait = holder_remaining + number_ahead * mean_cs_length[q]

spin_cost      = estimated_wait
suspend_cost   = alpha * cs_length * (1 + number_ahead)

SPIN     if spin_cost < suspend_cost
SUSPEND  otherwise
```

| Variable | Meaning | Source |
|---|---|---|
| `holder_remaining` | remaining critical-section work of the current holder | `holder.remaining_segment_work` |
| `number_ahead` | requests already in q's queue (spinners and suspenders alike) | `len(resource.request_queue)` |
| `mean_cs_length[q]` | mean critical-section length on q | `_compute_cs_means`, once at construction |
| `cs_length` | the blocked request's own critical section | `segment.length` |
| `alpha` | suspension-overhead ratio | `suspension_alpha` |

All quantities are unit-speed work, so the two sides are commensurable.

`spin_cost` is the processor time the request would burn busy-waiting.
`alpha * cs_length` is exactly the charge the runtime applies to a suspending
request (`_charge_suspension_overhead`). `(1 + number_ahead)` is a
CONTENTION-SCALED PENALTY: the charge is paid while the lock is held, so
under contention it lengthens lock-holding and hence blocking for others.

[PROJECT — EXPERIMENTAL] `(1 + number_ahead)` is a heuristic proxy, not an
exact analytical blocking quantity.

### Properties that follow from the form

* `alpha = 0` ⇒ `suspend_cost = 0` ⇒ the strict comparison never fires ⇒ V2
  is ALL-SUSPEND. This is a property of V2's own rule. It is **not** a claim
  of equivalence to LPP: V2 has a different queue discipline and no B-limit,
  and completion vectors are deliberately not compared.
* Larger alpha raises only `suspend_cost` ⇒ spinning becomes more attractive.
* `number_ahead` appears on BOTH sides, so deep queues do not mechanically
  force suspension — the failure of the rejected queue-depth prototype.
* `cs_length` appears only in `suspend_cost`, so a long critical section
  leans towards spinning and a short one towards suspending.

---------------------------------------------------------------------------
## 2. Lifecycle of one request
---------------------------------------------------------------------------

    [RUNNING, reaches a critical segment on q]
                 |
                 v
         +-------------------+
         | REQUEST ARRIVES   |   _enter_adaptive_segment
         +-------------------+
                 |
        lock free and admissible?
         /                   \
      yes                     no
       |                       |
       v                       v
  +----------+        +------------------+
  | ACQUIRE  |        | DECIDE (once)    |  policy.decide(ctx)
  | holder=r |        | Cost_spin vs     |
  | run NP   |        | Cost_suspend     |
  +----------+        +------------------+
       |                  /           \
       |            SPIN /             \ SUSPEND
       |                v               v
       |        +---------------+   +-----------------+
       |        | ENQUEUE(SPIN) |   | ENQUEUE(SUSPEND)|
       |        | status=       |   | charge alpha*L  |
       |        |   SPINNING    |   | release core    |
       |        | keep core     |   | status=SUSPENDED|
       |        +---------------+   +-----------------+
       |                \               /
       |                 \             /
       |                  v           v
       |            +-----------------------+
       |            | ONE LOGICAL FIFO      |   GQ_q, arrival order
       |            | QUEUE PER RESOURCE    |   entries carry mode
       |            +-----------------------+
       |                       |
       |               head, on release
       |                       v
       |            +-----------------------+
       |            | GRANT                 |   _release_adaptive_resource
       |            +-----------------------+
       |                  /           \
       |          was SPIN            was SUSPEND
       |             |                    |
       |             v                    v
       |     resume in place        become READY holder,
       |     status=RUNNING         enter HQ_i, dispatched
       |     (never lost core)      ahead of ordinary ready work
       |             \                    /
       |              \                  /
       v               v                v
    +-------------------------------------+
    | EXECUTE CRITICAL SECTION            |  non-preemptive
    | (suspended path runs (1+alpha)*L)   |
    +-------------------------------------+
                       |
                       v
    +-------------------------------------+
    | RELEASE: pop head of GQ_q, grant to  |
    | next by mode; holder=None if empty  |
    +-------------------------------------+

**Decision is made once.** A request's mode is fixed at enqueue and is never
re-evaluated while it waits. There is exactly ONE exception, and it is a
correctness rule, not a policy re-evaluation:

> **Forced demotion.** A granted lock holder sitting in HQ_i must not be
> blocked forever behind a non-preemptible spinner on the same processor —
> the lock would be held but idle and the entire queue would stall. The
> existing `_adaptive_demote_spinner` (simulator.py:1447) converts that
> spinner to SUSPENDED, charging it alpha*L. Its queue position and arrival
> stamp are untouched, so ordering is unaffected. This is mandated by the
> composition of the two parents and is retained unchanged; it is counted and
> reported separately (`_adaptive_demotions`) so it is never mistaken for a
> policy decision.

---------------------------------------------------------------------------
## 3. Data structures
---------------------------------------------------------------------------

### The single lock queue

`ResourceRuntimeState.request_queue: Deque[LockRequest]` — THE ordering
authority. The holder is not in it; it stays in `holder` as under every other
protocol.

```python
@dataclass(frozen=True)
class LockRequest:
    node: NodeInstance
    mode: WaitMode        # the policy's choice, never rewritten
    cs_length: float
```

Grant is `request_queue.popleft()`, so arrival order IS grant order by
construction. No cross-queue comparison and no arrival timestamps exist on
this path.

**LPP's SQ/PQ are not used as ordering structures by V2, and the B-limit is
not implemented in V2.** A per-task staging queue is precisely a second
ordering authority. LPP itself is untouched and keeps B = 1 as the baseline.
A regression test asserts that `_lpp_pending`, `_lpp_suspended` and
`wait_queue` stay empty on every V2 run.

### Additional state

* `_cs_mean: Dict[int, float]` — mean CS length per resource, computed once.
* `_adaptive_decision: Dict[int, int]` — `id(node)` → index into the log, so
  a forced demotion can be attributed to the decision it overrode without
  being counted as a decision.
* `_adaptive_charged: Dict[int, bool]` — makes "alpha·L charged exactly once
  per waiting episode" a checked invariant; the runtime raises if violated.

### Reporting

`WaitDecision` carries, per decision: `policy_version`, `alpha`,
`segment_index`, `number_ahead`, `holder_remaining`, `mean_cs_length`,
`estimated_wait`, `spin_cost`, `suspend_cost`, `critical_section`, `mode`,
`forced_demotion`. `AdaptiveLog` adds `mixed`, `demoted` and
`forced_demotions`. Every decision is reproducible from its own record.

Note: a vertex may access the same resource in several segments, so a
request is identified by (job, vertex, **segment**), not by (job, vertex,
resource).

---------------------------------------------------------------------------
## 4. How CAHL differs from FIFO, LPP and Adaptive V1
---------------------------------------------------------------------------

| | FIFO (Dinh) | LPP (Jiang) | Adaptive V1 | CAHL (V2) |
|---|---|---|---|---|
| Who decides | protocol, fixed | protocol, fixed | config, from alpha | each request, at run time |
| Decision inputs | none | none | alpha | alpha, W_q(t), R_q(t), L, L_bar_q, rho_c(t) |
| Waiting mode | always spin | always suspend | all-spin or all-suspend per run | per request; both occur in one run |
| Spin share | 100% | 0% | 0% or 100% | continuous in alpha |
| Ordering | one FIFO queue | SQ_i^q -> PQ_q, B-limited | two queues reconciled by timestamp | ONE FIFO queue, mode is a field |
| Overhead paid | none | alpha*L every request | alpha*L per request if in LPP mode | alpha*L only for requests that chose it |
| Processor state | ignored | ignored | ignored | read (rho) |
| alpha = 0 | unchanged | unchanged | = LPP | = LPP (by construction) |

Against **FIFO**: CAHL keeps the FIFO queue and the non-preemptive spin, but
lets a request give its processor back when there is other work for it and
the wait is long.

Against **LPP**: CAHL keeps suspension, holder priority (HQ_i first) and
non-preemptive critical sections, but stops paying alpha*L when the freed
processor has nothing to run, or when the inflation would be inflicted on a
deep queue.

Against **V1**: V1 answers the same question once per run. CAHL answers a
different question per request and can produce any mix. V1 remains in the
codebase as the reported baseline; it is not deleted.

---------------------------------------------------------------------------
## 5. Simulator components: reuse vs. modify
---------------------------------------------------------------------------

### Reused unchanged (scheduling model untouched, per principle 6)

* Federated/sequential allocation and `_install_plan` (simulator.py:269),
  shared cluster ready heaps (simulator.py:294).
* DAG execution, segment advance, release/completion, event loop.
* `_charge_suspension_overhead` (simulator.py:1178) — the alpha*L charge and
  its convention are the anchor of the cost model and must not change.
* `_lpp_suspend_running`, `_lpp_can_preempt`, HQ-before-RQ dispatch in
  `_schedule_all_cores` (simulator.py:841) — suspension mechanics and holder
  priority are reused verbatim.
* `_fifo_can_preempt` — spinner non-preemptibility.
* `_adaptive_demote_spinner` (simulator.py:1447) — forced demotion, unchanged.
* `AdaptiveLog`, `WaitDecision`, `WaitMode` — extended, not replaced.
* `AlphaOnlyPolicy` — kept as the V1 baseline.
* FIFO, LPP, MSRP paths — untouched.

### Modified (this is the complete list of touched files)

* **simulation/adaptive.py** — added `DecisionContext` and
  `ContentionAwarePolicy`; extended `WaitDecision` with the V2 diagnostic
  fields (defaults keep V1 records unchanged) and `AdaptiveLog` with
  `forced_demotions`, `record_demotion()`, `mixed`, `demoted`. The old
  rejected queue-depth prototype was renamed in its docstring so it is not
  confused with the real V2; its code is unchanged.
* **simulation/state.py** — added `LockRequest` and
  `ResourceRuntimeState.request_queue`.
* **simulation/simulator.py** — added `_compute_cs_means`,
  `_enter_cahl_segment`, `_cahl_suspend_running`, `_release_cahl_resource`,
  the `adaptive_policy_version` parameter (validated, default `"v1"`), and
  two-line version routing at the enter/release call sites.
  `_adaptive_demote_spinner` now records demotions in the log and asserts
  the single-charge invariant. **Every V1, FIFO, LPP and MSRP path is
  byte-unchanged.**
* **tests/test_adaptive_v2.py** — new, 70 tests.

Nothing else was touched: generation, allocation, sequential/federated
classification, cluster sizing, work-conserving execution, offloading, the
FIFO/LPP/V1 baselines and all figure scripts are unchanged.

---------------------------------------------------------------------------
## 6. Validation status
---------------------------------------------------------------------------

* 408 tests pass (338 pre-existing, unchanged, + 70 new).
* 189 instrumented runs (3 contention levels x 7 seeds x 9 alphas) with
  continuous invariant checking: no deadlock, no stranded request, no
  spinner without a core, no suspended vertex holding a core, no granted
  holder parked behind a non-holder.
* Mixed decisions occur in 7/7 runs at every alpha > 0.
* Thesis figures NOT regenerated. V2 is not promoted to default.
