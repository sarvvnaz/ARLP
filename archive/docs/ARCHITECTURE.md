# Technical Report: Architecture and Mechanisms

A working guide to this codebase for someone who has never read it. The goal
is that after reading you can inspect, debug and extend the implementation
with confidence, and that you know which parts rest on a published result and
which are this project's own choices.

**Status.** The thesis baseline is **Adaptive V1**, an overhead-aware static
protocol selector (§6.3), and it remains the default everywhere. **Adaptive
V2 — Contention-Aware Hybrid Lock** (§6.7) is a runtime per-request adaptive
protocol added afterwards; it is `[PROJECT — EXPERIMENTAL]`, opt-in via
`adaptive_policy_version="v2-cahl"`, and under evaluation. An earlier
queue-depth prototype that once carried the name "V2" was evaluated, rejected
and isolated (§6.6); it is a different rule and must not be confused with the
Contention-Aware Hybrid Lock. Thesis figures come from `thesis_figures.py`;
V2's own figures come from `v2_experiments.py` and are written to
`figures/v2/`.

Everything below was verified against the code as it stands, not against
older notes. Where a comment or docstring disagrees with the code, that is
called out explicitly in **§13 Documentation inconsistencies**. Where the
semantics are subtle or I judge them likely to cause bugs, that is in
**§11 Known conceptual risks**. Claims I could not justify from either the
code or a supplied paper are marked as such rather than guessed.

---

## 0. Orientation

The project studies three questions:

1. **Federated scheduling** — how many dedicated processors a parallel DAG
   task needs, and when that stops fitting.
2. **Heterogeneous platform and offloading** — whether shipping a whole task
   to a faster edge server pays for itself.
3. **Synchronization** — how spin-based and suspension-based locking compare,
   and whether a rule that selects between them from the suspension overhead
   ratio does better. (It selects *per run*, not per request; the per-request
   variant was tried and rejected — §6.6.)

Three layers, executed in order:

```
   generation/          →   allocation/          →   simulation/
   build task sets          decide where each        run the schedule
   and the platform         task runs, and how       event by event
                            many processors
                                  ↑
                            analysis/  (paper blocking tests, offline only)
```

`analysis/` sits to the side: it holds the *analytical* blocking tests from
the papers. It never runs during simulation.

**A distinction that matters throughout, and that the code keeps separate:**

| Term | Meaning | Where computed |
|---|---|---|
| **allocation feasibility** | The mapper found a placement whose bound fits the deadline, *ignoring locking*. | `allocation/`, `plan.feasible` |
| **analytical schedulability** | A paper blocking test passes (Dinh's for FIFO, Jiang's for LPP). | `analysis/` |
| **observed schedulability** | Zero deadline misses in the discrete-event simulation. | `simulation/` |

These are three different things and routinely disagree. Adaptive has no
analytical test at all, so it can only ever appear in the third column.

**Repository layout after the freeze:**

| path | role |
|---|---|
| `thesis_figures.py` | the six final figures, CSV, configs, captions |
| `figures/` | final figure set; older output in `figures/superseded/` |
| `results/` | raw CSV, per-figure config JSON, captions, summary table |
| `experimental/` | Adaptive V2 study scripts, **not** part of the thesis |
| *(removed)* | superseded figure and debug scripts were deleted in the cleanup pass; see §15 |

---

## 1. Sources and provenance legend

Three supplied papers are actually used:

- **Dinh et al.**, *Blocking Analysis for Spin Locks in Real-Time Parallel
  Tasks*, IEEE TPDS 29(4), 2018 — FIFO spin locks, blocking analysis, and the
  federated core-sizing lemma (which Dinh attributes to Li et al.).
- **Jiang et al.**, *Scheduling and Analysis of Parallel Real-Time Tasks with
  Semaphores*, DAC 2019 — LPP (Limited Pending Protocol), the SQ/PQ/HQ queue
  structure, the `B` limit, and the `L* = (1+α)L` overhead abstraction.
- **Voudouris et al.** — heterogeneous platform model and the allocation
  algorithm skeleton.

The code uses three tags consistently, and this report uses the same:

- `[PAPER]` — behaviour taken directly from a paper, usually with the quoted
  sentence in the docstring.
- `[INTEGRATION]` — an adaptation needed to make a paper fit this project's
  setting, where the paper does not cover the case.
- `[PROJECT]` — this project's own assumption or heuristic, with no paper
  backing.

A fourth tag appears on the suspension overhead:
`[PAPER-ALIGNED EXPERIMENTAL MODEL]` — an experimental knob that reproduces a
paper's abstraction exactly (`L* = (1+α)L`), but which the paper defines only
analytically and never for a simulator.

**The adaptive protocol is entirely `[PROJECT]`.** FIFO and LPP are its parent
mechanisms. It has no published blocking analysis and must never be presented
as paper-proven.

A fifth tag applies to Adaptive V1's threshold: `[PAPER-INFORMED]` — a
constant imported from another paper's *experimental* setting (Jiang's
overhead sensitivity puts the spin/suspend crossover near α = 0.8), used as a
baseline value rather than derived or fitted. It is not a theorem.

---

## 2. Data model

Defined in `model/`.

**Task** (`model/task.py`) — one periodic DAG task. Implicit deadlines
throughout: `D_i = T_i`. Key derived quantities:

- `wcet` (`C_i`) — total work, the sum of all real vertex WCETs.
- `critical_path_length` (`L_i`) — the span, longest source-to-sink path.
- `utilization` (`U_i = C_i / D_i`).

The graph carries two dummy vertices (source and sink) that hold no work;
`real_nodes()` excludes them. Every traversal you write should use
`real_nodes()` unless you specifically want the dummies.

**Node** — one vertex. Carries `wcet`, an optional `core_id` (see the warning
in §11.2), and a list of **Segments**.

**Segment** (`model/segment.py`) — a contiguous stretch of a vertex's
execution, either normal or critical. A segment is critical iff
`resource_id is not None`. This is the unit the runtime executes and the unit
a lock protects.

**Core / Server** (`model/platform.py`, `model/server.py`) — a core has an
`id`, a `speed`, and a `server_id` (`None` means local). Servers group cores.
`server.is_local` distinguishes the local machine from edge servers.

**TaskSet** — tasks, resources and cores together, plus `hyperperiod`, which
is the default simulation horizon.

### The core invariant of decomposition

```
sum(segment.length for segment in node.segments) == node.wcet
```

Decomposition **partitions** a vertex's existing execution time into normal
and critical stretches. It never adds work. The simulator enforces this at
startup (`_validate_static_mapping`, `simulator.py:347`) and raises if it is
violated — a useful tripwire if you touch generation.

---

## 3. Stage 1 — Generation

`generation/generator.py` orchestrates; helpers do the work.

**Platform.** Local cores at `local_speed`, then `num_edge_servers` servers of
`cores_per_edge_server` cores each, with speeds drawn from `cfg.edge_speeds`.

**Task utilizations.** Two modes:

- *Mixed* (default) — RandFixedSum over `[0, U_sum]` where
  `U_sum = num_cores × u_norm`. Produces a blend of light and heavy tasks.
  This is the workload for the offloading experiments.
- *Heavy-only* (`heavy_only=True`) — every task has `U_i > 1`, drawn in
  `[heavy_u_min, heavy_u_max]`. Every task then needs a federated cluster.
  This is the workload for the federated and synchronization experiments.

> **Feasibility window for heavy-only.** Generation can only succeed while
> `n·u_min ≤ m·u_norm ≤ n·u_max`. At `n=4, m=16, u_min=1.25, u_max=3.0` that
> is `u_norm ∈ [0.3125, 0.75]`. Outside it **no task set exists**, which is
> categorically different from a task set being generated and rejected. Sweeps
> must not plot "0% schedulable" for a point where nothing could be generated.

**DAG shape.** Erdős–Rényi with `edge_prob`, `nodes_per_task` vertices, plus
source/sink. Optional `heavy_theta_range` constrains `θ = L/D`; this exists
because the federated requirement `m_i = ⌈(C−L)/(D−L)⌉` diverges as `L → D`,
producing tasks that are infeasible for reasons unrelated to anything being
studied.

### 3.1 Critical-section decomposition (a confusing one)

`generation/resources.py`. Two steps, and it helps to keep them separate:

**Step 1 — who accesses what.** For each resource, `accesses_per_resource`
requests are handed out. Each request picks a random task, then a random
vertex of that task. So `accesses_per_resource` is a **global** count per
resource, spread across all tasks, *not* a per-task count. A vertex can
collect several requests, including several to the same resource.

**Step 2 — carve the vertex.** `build_node_body` splits the vertex:

```
critical_total = node.wcet × csp
normal_total   = node.wcet − critical_total
```

Both totals are then split into pieces with RandFixedSum and interleaved as
`normal, critical, normal, critical, …, normal` — so a vertex with `k`
requests gets `k` critical segments and `k+1` normal ones.

**What `csp` is and is not.** It is the *fraction* of a vertex's execution
spent inside critical sections: `csp=0.5` means half. It does **not** change
`C_i`, `L_i` or `U_i` — only how much of the existing work is held under a
lock. `config.py` records that an earlier reading treated `CSP = [0.1, 1]` as
percentage *points* (0.1%–1%), which made critical work far too small for
blocking to matter; the current reading is the fraction. `csp = 1.0` is
degenerate: the vertex is entirely critical sections with zero-length normal
segments.

`Config.check()` enforces `0.1 ≤ csp ≤ 1.0`. Experiments that need lower
values subclass with a `LooseConfig` that relaxes only this bound.

### 3.2 An RNG coupling trap

`_generate_cores` draws one speed per edge server from the shared RNG
**before** any task is generated. Consequences:

- With a **single-valued** `edge_speeds` tuple, `rng.choice` consumes no RNG
  state, so the generated task set is identical regardless of how many edge
  servers exist.
- With a **multi-valued** tuple, each server consumes a draw, so changing
  `num_edge_servers` silently changes the workload.

Any experiment that varies the server count while claiming "same task sets"
must pin `edge_speeds` to one value — and should verify it by hashing the
workload rather than trusting this note.

---

## 4. Stage 2 — Allocation and offloading

`allocation/`. Input: a `TaskSet`. Output: an `AllocationPlan`.

For each task the allocator evaluates every server and picks a placement. Two
execution modes, and the distinction is central:

- **SEQUENTIAL** — the whole DAG runs on **one** processor, sharing it with
  other sequential tasks under partitioned EDF. The deadline guarantee comes
  from the EDF utilization test on that partition, not from the DAG's own
  span.
- **FEDERATED** — the DAG gets a **dedicated, exclusive cluster** of
  processors that no other task may touch.

Sequential is tried first. Federated is therefore only reached when the DAG
does not fit on one processor, i.e. `u_i(s) > 1` — which is exactly Dinh's
precondition for the sizing lemma.

### 4.1 Federated cluster sizing

`allocation/homogeneous.py`. `[PAPER]`, and unusually well-supported: all
three papers agree on the same formula.

```
m_i = ⌈ (C_i − L_i) / (D_i − L_i) ⌉
```

In plain language: the span `L_i` is unavoidable — no number of processors
makes a DAG finish faster than its longest dependency chain. The remaining
work `C_i − L_i` can be spread across processors. The formula asks how many
processors make the spread-out part fit in the slack `D_i − L_i` that the span
leaves behind.

The realized bound is Graham's:

```
R_i(m) = L_i + (C_i − L_i)/m
```

decreasing in `m`, tending to `L_i`. So **no `m` helps once `L_i ≥ D_i`**.

Assumptions the bound carries, all of which the runtime must honour or the
bound is void: identical processors within a cluster; dedicated (no
interference); **greedy / work-conserving** execution inside the cluster;
implicit deadlines; and **no resource sharing** — blocking is explicitly
outside this bound and is added on top later by `analysis/`.

### 4.2 Whole-task offloading

`allocation/offload.py`. This module is `[INTEGRATION]` in its entirety and
says so.

The project specification defines communication only *between two vertices*,
and only when they sit on different servers. Under whole-task offloading every
vertex of a DAG runs on one server, so by the specification's own rule the
internal communication of an offloaded DAG is **exactly zero** and the
specification supplies no task-level transfer cost at all.

Charging nothing would make a faster edge server unconditionally better, which
is not an experiment. So the project introduces:

```
local:  0
edge:   offload_factor × CCR × C_i      (charged ONCE per DAG)
```

This reuses an already-generated quantity rather than inventing a new random
model, but it is **not** derived from the specification and **not** a theorem.
It is meant to be swept, which is why `offload_factor` exists.

> **Important:** this delay is applied in the allocation bound only. It never
> reaches the simulator. See §11.1 — this is the most consequential gap I
> found.

### 4.3 PlatformState and its invariants

`allocation/candidate.py`. Tracks what is committed:

- `reserved: {core_id → task_id}` — cores held exclusively by a federated
  cluster.
- `edf_load: {core_id → utilization}` and `edf_tasks: {core_id → [task_id]}` —
  P-EDF partitions hosting sequential tasks.

**Invariant: a core is either reserved or a P-EDF partition, never both.**
`add_cluster` and `add_sequential` both raise if this would be violated. Good
tripwires.

> **`reserved_cores` undercounts occupancy.** `AllocationPlan.reserved_cores`
> is `len(state.reserved)`, which counts only federated cores. A core running
> only sequential tasks is *occupied but not reserved*. Do not report this as
> "processors used". The honest count is the union of `state.reserved` and
> `{core for core, tasks in state.edf_tasks.items() if tasks}`.

`plan.feasible` is simply "no task ended up in `unplaced`". It is an
**analytical, lock-free** screen.

---

## 5. Stage 3 — The simulation core

`simulation/simulator.py`, ~2180 lines. A discrete-event simulator over the
hyperperiod.

**Event loop.** Events (releases, ready times, segment boundaries) drive
`self.now` forward. Each step: process events at the current time, advance
finished segments, then re-run `_schedule_all_cores` until nothing changes.

**Installing the plan** (`_install_plan`, `simulator.py:293`). One structural
trick makes federated scheduling work: **all processors of a cluster share a
single ready-heap list object.** The ordinary per-core loop then becomes
work-conserving over the cluster for free — an idle cluster processor pops the
next ready vertex of that DAG regardless of which core "owns" it. This is what
makes the greedy assumption behind the sizing bound actually hold at runtime.

Consequently `TaskPlacement.home_core` is **only a bookkeeping handle** for a
federated task; it pins nothing.

**Speed scaling.** `work_done = dt × core_state.core.speed`
(`simulator.py:1985`). A segment of length `L` on a speed-2 core finishes in
`L/2` time units. This is the only place heterogeneity enters the runtime.

**Priorities.** EDF (`simulation/edf.py`), with protocol-specific overrides on
top of it.

**Protocol `"none"`.** `_enter_current_segment` (`simulator.py:1270`) simply
has no branch for it. Critical segments execute as ordinary work; no lock is
ever taken. This is the correct baseline for experiments that must exclude
synchronization entirely, and it is what the federated and offloading figures
use.

---

## 6. The protocols

All three share: one holder per resource, mutual exclusion, non-nested
critical sections (the code raises on nesting), non-preemptive critical
sections, and FIFO grant order by arrival.

They differ in exactly one thing: **what a blocked vertex does with its
processor.**

### 6.1 FIFO spin locks — `[PAPER]` Dinh et al.

`_enter_fifo_segment` (`simulator.py:1290`), `_release_fifo_resource`
(`simulator.py:1842`).

**Lock free:** take it, keep running, continue non-preemptively.

**Lock busy:** append to `resource.wait_queue`, set status `SPINNING`, record
`spin_started_at`, and call `_close_execution_slice(stop_reason="spin")`.

**The core is NOT released.** `_close_execution_slice` ends the accounting
slice; it does not free the processor. The vertex stays installed. That is the
definition of busy-waiting, and it is why spinning shows up as *work blocking*
in Dinh's analysis: the processor is consumed doing nothing.

**Preemption:** spinning and critical sections are non-preemptive
(`_fifo_can_preempt`). Outside them a vertex is preemptible.

**On release:** the head of `wait_queue` becomes the holder and **resumes in
place** on the core it never gave up. The code asserts this
(`"FIFO spinner lost its core"`).

**Overhead charged:** none. A spinner never context-switches. `spin_time`
accumulates, but that is measurement, not an added charge.

### 6.2 LPP — `[PAPER]` Jiang et al.

`_enter_lpp_segment` (`simulator.py:1440`) and neighbours.

Three queues, and the naming is worth getting straight:

| Queue | Scope | Holds |
|---|---|---|
| `SQ_i^q` | per **task**, per resource | suspended waiters |
| `PQ_q` | per **resource** | waiters promoted and eligible to be granted |
| `HQ_i` | per **task** | ready vertices *that hold a lock* |

`HQ_i` is not a separate list in this implementation — it is expressed as a
*predicate* on the ready heap: "ready and `held_resource is not None`"
(`simulator.py:1155`). Worth knowing when you go looking for it.

**The `B` limit.** `[PAPER]` Rule: at any time a task may have at most `B`
vertices either in `PQ_q` or holding `l_q`. Default `lpp_b = 1`, which the
paper finds best. Implemented in `_lpp_pending_count` and `_lpp_refill_pending`.
The point is to stop one task from flooding a resource's pending queue.

**Lock free:** granted **only if** the lock is free **and** `PQ_q` is empty
**and** the task is under its `B` budget. Note this is stricter than FIFO — a
free lock is not sufficient.

**Lock busy (or budget exhausted):** append to `SQ_i^q`, then
`_lpp_suspend_running`, which **releases the processor**
(`_stop_running`) and sets status `SUSPENDED`. Then refill `PQ_q` from the
`SQ` queues and try to grant.

**Holder priority:** `_lpp_can_preempt` (`simulator.py:1570`) implements the
paper's rule — a running lock holder is never preempted; a running non-holder
*is* preempted by a ready holder of the same task. In the scheduling loop, a
ready holder is picked ahead of ordinary ready work (`simulator.py:1148-1160`).

**On grant:** the winner becomes a holder and enters `HQ_i` — it becomes
**ready, not running**. It still has to be dispatched onto a core. This is the
structural difference from FIFO, where the winner is already on a core.

**Overhead charged:** `α × L` once per suspension, added to the request's
remaining work. See §7.

### 6.3 Adaptive V1 — `[PROJECT]`, the final adaptive policy

`simulation/adaptive.py::AlphaOnlyPolicy` (the rule) and
`_enter_adaptive_segment` (`simulator.py`). The rule is isolated from the
runtime so it can be replaced without touching the simulator.

**Adaptive V1 is an overhead-aware STATIC PROTOCOL SELECTOR:**

```
alpha <= 0.8  ->  LPP  / SUSPEND
alpha >  0.8  ->  FIFO / SPIN
```

It is **not** queue-depth aware and **not** per-request contention-adaptive.
`alpha` is one global constant, so every blocked request in a run evaluates
the same predicate and reaches the same answer: the spin share is always
exactly 0% or 100%, never mixed. V1 selects one parent protocol for the
whole run.

`decide()` ignores both of its arguments — `waiting_tasks` because V1 carries
no queue awareness, and `critical_section` because the threshold is on the
dimensionless ratio alpha, not on any absolute time.

**Where 0.8 comes from.** `[PAPER-INFORMED, NOT A THEOREM]` Jiang et al.'s
overhead-sensitivity experiment reports the suspension-based method falling
below the spin-based method for alpha above roughly 0.8 under *their*
baseline. It is imported as a baseline constant. It is **not** derived from
this project's cost equations and **not** fitted to this project's measured
crossover — which is earlier, between alpha = 0.5 and 0.6 on Baseline B. That
mismatch costs V1 up to 14 points of schedulability at alpha = 0.8 and is
reported as a result rather than tuned away.

**Step by step, on a request:**

1. If the lock is free — take it. No decision is recorded.
2. Otherwise ask the policy (which consults only `alpha`), stamp an arrival
   time in `_adaptive_arrival`, and record a `WaitDecision`.
3. **SPIN path** — identical to FIFO: append to `resource.wait_queue`, status
   `SPINNING`, keep the core.
4. **SUSPEND path** — identical to LPP: append to `SQ_i^q`, call
   `_lpp_suspend_running` (releases the core, charges `alpha x L`), refill
   `PQ_q`, grant. It *reuses LPP's own helpers* rather than reimplementing
   suspension, which is what makes the equivalences in §6.4 exact.
   If the `B` limit blocked promotion, `_adaptive_b_limited` increments and
   the decision is flagged `b_limited=True`.

> **`WaitDecision.waiting_tasks` is diagnostic only.** The simulator still
> computes a queue depth via `_adaptive_queue_depth()` so contention stays
> observable in the log, but V1 ignores it entirely. It influences no
> scheduling decision. See §6.6 for the prototype that did use it.

**Grant order across two waiting styles.** `_release_adaptive_resource`
compares the head of `wait_queue` (spinners) against the head of `PQ_q`
(suspended waiters) by recorded arrival stamp and serves the earlier one.
Each winner is woken in the style it chose. **Arrival order is preserved
across both styles** — the invariant this code exists to maintain.

Under V1 only one of the two queues is ever populated in a given run, so the
merge is exercised only by the experimental V2 path. It is retained because
it is what makes the two styles composable at all.

**Spinner demotion / holder priority — `[PROJECT]` composition rule.**
`_adaptive_demote_spinner`. Neither parent needs it: under FIFO a granted
waiter is already spinning on its own core, and under LPP nobody spins. Only
a *mixture* can park a granted holder in `HQ_i` behind a non-preemptible
spinner, leaving the lock held but idle. The rule is
`HQ holder > spinner > ordinary ready`; the displaced spinner keeps its queue
position and arrival stamp, becomes `SUSPENDED`, and is charged `alpha x L`.

> **Under V1 the demotion path is unreachable**, verified at every alpha
> (`test_v1_never_triggers_demotion`). All-suspend produces no spinners;
> all-spin grants to waiters that resume in place, so no holder ever sits in
> `HQ_i` needing a core. Demotion *semantics* are unchanged — only its
> reachability. It becomes live again only under the V2 prototype.

### 6.4 Degenerate cases — how Adaptive relates to its parents

V1 is a static selector, so it does not merely *approach* its parents at the
extremes — it **is** one of them at every alpha. All verified by tests
comparing completion-time vectors, not just pass counts:

- **α = 0** → suspends, zero overhead charged, byte-identical to plain LPP.
  Test: `test_req1_alpha_zero_reproduces_zero_overhead_lpp`.
- **0 < α ≤ 0.8** → still always suspends, now *with* a real charge, so it
  equals LPP **at the same α**. Test:
  `test_req3_always_suspend_equals_lpp_at_the_same_nonzero_alpha`.
- **α > 0.8** → always spins, pays no suspension overhead, equals FIFO.
  Test: `test_req4_always_spin_equals_fifo`.
- **The spin share is only ever 0.0 or 1.0.** Test:
  `test_v1_cannot_mix_modes`.

Because the equivalences are exact and the tests compare completion-time
vectors, they are a strong regression net. If you change the adaptive code and
these break, you have changed semantics, not just performance.

### 6.5 Side-by-side

| | FIFO | LPP | Adaptive V1 |
|---|---|---|---|
| Lock free | take it | take it *if* `PQ` empty and under `B` | take it |
| Lock busy | spin | suspend | spin or suspend, chosen **once per run** from α |
| Decision input | — | — | α only (not queue depth, not `L`) |
| Core while waiting | **retained** | **released** | whichever parent α selected |
| Waiter queue | `wait_queue` | `SQ_i^q` → `PQ_q` | the selected parent's queue |
| Holder priority | n/a | `HQ_i` before `RQ_i` | `HQ_i` > spinner > ready (unreachable under V1) |
| Overhead | none | `α·L` per suspension | `α·L` per suspension when α ≤ 0.8, else none |
| Mode mixing | n/a | n/a | **never** — spin share is 0% or 100% |
| Source | `[PAPER]` Dinh | `[PAPER]` Jiang | `[PROJECT]`, threshold `[PAPER-INFORMED]` |


### 6.6 The rejected queue-depth prototype — `[EXPERIMENTAL]`, not in the thesis

> **Naming.** This rule was historically called "Adaptive V2". It is **not**
> the Contention-Aware Hybrid Lock described in §6.7, which now carries that
> name. This section documents the earlier rule and why it was rejected.

`simulation/adaptive.py::CostBasedPolicy`, kept under a clearly marked
EXPERIMENTAL section at the bottom of that file. **The runtime never
constructs it.** Only `experimental/adaptive_v1_v2_compare.py` does, by
overriding `Simulator.adaptive_policy` after construction.

```
Cost_spin    = waiting_tasks x L
Cost_suspend = alpha         x L
SPIN iff Cost_spin <= Cost_suspend    =>    SPIN iff waiting_tasks <= alpha
```

Its queue-depth input was corrected first — `_adaptive_queue_depth()` counts
holder + spinners + SQ + PQ, replacing an earlier version that counted only
spinners — and V2 still lost to V1 at every alpha (100 task sets,
Baseline B):

- **alpha < 1: the rule is inert.** `waiting_tasks` is an integer >= 1, so
  `waiting_tasks <= alpha` can never fire and V2 degenerates to pure LPP.
  Measured spin share 0.0% at every alpha <= 0.9, identical to V1 and LPP.
- **alpha >= 1: the rule is active and harmful.** V2 scored 33-70 where V1
  scored 89, because each suspension adds `alpha x L` *inside* the critical
  section and lengthens blocking for everyone queued behind. The rule
  suspends when the queue is deep, which is exactly when suspending is most
  damaging to others.

The limitation is the cost model, not the contention measurement. See §11.5.


### 6.7 Adaptive V2 — Contention-Aware Hybrid Lock `[PROJECT — EXPERIMENTAL]`

`simulation/adaptive.py::ContentionAwarePolicy`, reached only with
`adaptive_policy_version="v2-cahl"`. V1 stays the default, so no existing
experiment changes meaning.

**Adaptive V2 introduces a runtime contention-aware hybrid locking protocol.
Each blocked request independently evaluates the estimated cost of spinning
versus suspension and selects its waiting behaviour, while preserving FIFO
resource ordering.** It is one protocol with one queue, one grant order, one
decision rule and two possible waiting behaviours — not a selector that
switches the system between FIFO and LPP.

The rule, evaluated once per blocked request and never re-evaluated:

```
estimated_wait = holder_remaining + number_ahead x mean_cs_length[q]
spin_cost      = estimated_wait
suspend_cost   = alpha x cs_length x (1 + number_ahead)
SPIN if spin_cost < suspend_cost else SUSPEND
```

`(1 + number_ahead)` is a contention-scaled penalty: the `α·L` charge is paid
while the lock is held, so under contention it lengthens lock-holding for
everyone behind. It is a transparent heuristic proxy, **not** an exact
analytical blocking quantity and not a theorem.

**Ordering.** `ResourceRuntimeState.request_queue` is the single ordering
authority; spinners and suspenders sit in it together in arrival order, each
entry carrying its own mode, and grant is a plain `popleft`. LPP's `SQ_i^q` /
`PQ_q` are not used for ordering on this path and the B-limit is not applied
— a regression test asserts those structures stay empty on every V2 run. LPP
itself is untouched and keeps `B = 1`.

**Reuse.** FIFO supplies the spin mechanics (processor retention, spinner
non-preemptibility); LPP supplies the suspension mechanics (`α·L` charge,
processor release, ready-holder wake-up, `HQ_i` holder priority). These are
implementation building blocks, not alternating protocols.

**Forced demotion** stays a correctness mechanism: a granted holder must not
stall behind a non-preemptible spinner, so the spinner is demoted, keeping its
queue position. It is counted apart from the decision log
(`AdaptiveLog.forced_demotions`), which is why V2 reports **two** spin
metrics: the *policy* spin ratio (what the rule chose) and the *effective*
spin ratio (what remained spinning).

**α = 0** makes `suspend_cost` zero, so every blocked request suspends. V2 is
then all-suspend — this is a property of its own rule and **not** equivalence
to LPP, because the queue discipline differs and there is no B-limit.

#### The four protocols, distinguished

| | FIFO | LPP | Adaptive V1 | Adaptive V2 |
|---|---|---|---|---|
| What it is | fixed **spinning** policy | fixed **suspension** policy | **configuration-time** protocol selector | **runtime per-request** adaptive protocol |
| Who decides | protocol, fixed | protocol, fixed | configuration, from α | each blocked request, at run time |
| Decision inputs | none | none | α | α, queue depth, holder remaining, own and mean critical-section length |
| Mode mixing | n/a | n/a | never — 0% or 100% | any value in between |
| Ordering | one FIFO queue | `SQ_i^q` → `PQ_q`, B-limited | the selected parent's queue | one FIFO queue, mode is a field |
| Overhead | none | `α·L` every request | `α·L` per request if it selected LPP | `α·L` only for requests that chose to suspend |
| Status | `[PAPER]` Dinh | `[PAPER]` Jiang | `[PROJECT]` | `[PROJECT — EXPERIMENTAL]` |

Design record: `ADAPTIVE_V2_DESIGN.md`. Tests: `tests/test_adaptive_v2.py`.
Experiments and figures: `v2_experiments.py` → `figures/v2/`, `results/v2/`.

---

## 7. The suspension overhead α

**`[PAPER-ALIGNED EXPERIMENTAL MODEL]` — Jiang et al.: `L* = (1 + α) L`.**

Jiang models context-switch cost by inflating each request length in the
*bound*. Their evaluation has no simulator, so they never say how a runtime
should charge it. Without a runtime counterpart suspension is free at run time
while spinning burns a processor, which makes LPP unconditionally better for
reasons that are an artefact of the model rather than of the protocol.

So the runtime reproduces the abstraction exactly:

```
suspension overhead = α × L,  charged ONCE per suspension episode
⇒ a suspended critical section costs (1 + α) × L
```

Charged at `_charge_suspension_overhead` (`simulator.py:1495`) via
`node.remaining_segment_work += amount`.

**α is a dimensionless ratio from Jiang's abstraction, not a measured physical
context-switch latency.** It should be swept, not calibrated. `α = 0` recovers
the original overhead-free behaviour exactly.

Both sides use one convention: the analytical test inflates `L` to `(1+α)L`
(`analysis/lpp.py:88`) and the runtime adds `α·L` to reach the same total. The
adaptive policy prices its suspend branch identically. This alignment is
asserted by `test_req5_runtime_and_policy_share_one_alpha_convention`.

FIFO never suspends, so **no value of α affects FIFO** — asserted across
`α ∈ {0, 0.5, 1, 4, 10⁶}` by `test_req2_fifo_is_unaffected_by_alpha`.

> **Historical note.** An earlier project convention charged `2α·L` (once to
> suspend, once to resume) with threshold `2α`. The two are related by
> `α_new = 2·α_old`, which preserves both the charge and the threshold — so
> results at corresponding points are numerically identical and only the axis
> label changes. Any α quoted in older notes needs doubling.

---

## 8. Worked example: one blocked request, three protocols

Setup. Resource `R1` is held by vertex `H`, which has `10` time units of
critical section left. Vertex `W` (a different task) requests `R1` at `t=0`.
Its own critical section is `L = 20`. One other vertex `X` is already spinning
in the queue ahead of `W`. Take `α = 2`, all cores at speed 1.

**FIFO**

```
t=0    W finds R1 busy → appends to wait_queue → status SPINNING
       W KEEPS its core, burning it
t=10   H releases → X (queue head) becomes holder, resumes in place
t=?    X runs its critical section; W still spinning, still burning its core
later  X releases → W becomes holder, resumes in place on the same core
```

W pays no overhead. Its critical section is `20`. But its core was occupied and
useless for the whole wait, and that time counts as *work blocking*.

**LPP**

```
t=0    W finds R1 busy → appended to SQ_W^R1
       α·L = 2 × 20 = 40 added to W's remaining segment work
       W RELEASES its core → status SUSPENDED
       PQ refilled under B; another vertex may now use that core
t=10   H releases → PQ head granted → becomes a READY HOLDER in HQ
       it must still be dispatched onto some core
later  W granted → enters HQ → dispatched → runs 20 + 40 = 60
```

W's core was available to others while it waited, but its critical section now
costs `60` instead of `20`, and it holds the lock for all `60`.

**Adaptive V1**

V1 consults only α, so the outcome is decided before the request is even
made — the queue state above is irrelevant to it.

```
alpha = 2.0  (>  0.8)  →  SPIN  →  W behaves EXACTLY as the FIFO case above:
                          keeps its core, pays no overhead, critical section 20

alpha = 0.5  (<= 0.8)  →  SUSPEND → W behaves EXACTLY as the LPP case above:
                          releases its core, charged α·L = 10, section 30
```

Every other blocked request in the same run resolves the same way, so a run is
wholly FIFO-like or wholly LPP-like. There is no third behaviour to describe —
that is the point of a static selector, and why demotion never fires (§6.3).

---

## 9. Provenance summary

| Mechanism | Status | Source / note |
|---|---|---|
| Federated sizing `⌈(C−L)/(D−L)⌉` | `[PAPER]` | Dinh Lemma 1 (from Li et al.); Jiang §5; Voudouris Eq. 9 all agree |
| Graham bound `L + (C−L)/m` | `[PAPER]` | classical |
| FIFO spin semantics | `[PAPER]` | Dinh §2, quoted in the docstring |
| FIFO blocking analysis `BC_i`, `BL_i` | `[PAPER]` | Dinh Defs 1–2, Lemma 2 |
| LPP SQ/PQ/HQ, `B` rule | `[PAPER]` | Jiang §3, rules quoted inline |
| LPP response-time analysis | `[PAPER]` | Jiang Lemmas 3,5,7,8,9; Theorem 1 |
| `L* = (1+α)L` | `[PAPER]` | Jiang §6 — but applied to SEM-XU, **not** LPP |
| Applying `(1+α)` to LPP | `[INTEGRATION]` | LPP is also suspension-based; stated in `analysis/lpp.py` |
| Charging `α·L` at **runtime** | `[PAPER-ALIGNED EXPERIMENTAL MODEL]` | Jiang defines it analytically only |
| Contention scoped per server | `[INTEGRATION]` | a lock cannot span machines; Dinh assumes one platform |
| Allocation order (hardest first) | `[INTEGRATION]` | keeps Voudouris Alg. 2's principle, drops dynamic re-evaluation |
| Whole-task offload cost | `[INTEGRATION]` | spec gives no task-level cost; `factor × CCR × C_i` is invented |
| `csp` as a fraction | `[PROJECT]` | reading of the spec's `CSP = [0.1, 1]` |
| Adaptive V1 selector | `[PROJECT]` | no paper, no blocking analysis |
| V1 threshold 0.8 | `[PAPER-INFORMED]` | Jiang's overhead sensitivity; a baseline constant, not a theorem, not fitted |
| Adaptive V2 cost rule | `[EXPERIMENTAL]` | evaluated and rejected; isolated, never in the runtime |
| Spinner demotion | `[PROJECT]` | needed only by the mixture |
| Cluster shared ready-heap | `[PROJECT]` | implements the greedy assumption the bound requires |

---

## 10. Debugging guide

### 10.1 Where each mechanism lives

| To change / inspect | Go to |
|---|---|
| DAG shape, utilizations, periods | `generation/generator.py`, `generation/dag.py` |
| Who accesses which resource; CSP carving | `generation/resources.py` |
| Sequential vs federated choice | `allocation/candidate.py` |
| Cluster size formula | `allocation/homogeneous.py::required_cores` |
| Offload cost | `allocation/offload.py` |
| Commit order, plan assembly | `allocation/allocator.py` |
| Event loop, dispatch, preemption | `simulator.py::_schedule_all_cores`, `_dispatch` |
| FIFO | `_enter_fifo_segment`, `_release_fifo_resource`, `_fifo_can_preempt` |
| LPP | `_enter_lpp_segment`, `_lpp_*`, `_release_lpp_resource`, `_lpp_can_preempt` |
| Adaptive V1 rule (final) | `simulation/adaptive.py::AlphaOnlyPolicy` |
| Adaptive V2 rule (experimental) | `simulation/adaptive.py::CostBasedPolicy`, EXPERIMENTAL section |
| Queue depth (diagnostic) | `simulator.py::_adaptive_queue_depth` |
| Final figures | `thesis_figures.py` |
| Adaptive runtime | `_enter_adaptive_segment`, `_release_adaptive_resource`, `_adaptive_demote_spinner` |
| α charge | `simulator.py::_charge_suspension_overhead` |
| Paper blocking tests | `analysis/fifo_spin.py`, `analysis/lpp.py` |

### 10.2 State that matters

On a `NodeInstance`: `status` (`READY`/`RUNNING`/`SPINNING`/`SUSPENDED`),
`held_resource`, `waiting_for_resource`, `current_core_id`,
`remaining_segment_work`, `spin_started_at`, `suspend_started_at`,
`spin_time`, `suspend_time`.

On the simulator: `resources[q].holder`, `resources[q].wait_queue` (spinners),
`_lpp_suspended[(task,q)]` (`SQ`), `_lpp_pending[q]` (`PQ`),
`_adaptive_arrival`, `_adaptive_b_limited`, `_adaptive_demotions`,
`suspension_overhead_time`, `suspension_events`.

On the result: `spin_time`, `suspend_time`, `suspension_overhead`,
`suspension_events`, `adaptive` (the `AdaptiveLog`), `jobs`.

### 10.3 Counters and logs to check first

`result.adaptive` gives `total`, `spins`, `suspends`, `spin_share`,
`suspend_share`, `lpp_path_used`, `b_limited`, and `report(limit=n)` which
prints per-decision lines with costs and the chosen mode. Every `WaitDecision`
carries `waiting_tasks`, `critical_section`, `spin_cost`, `suspend_cost`,
`used_lpp_path`, `b_limited`.

`Simulator(trace=True)` emits per-event lines for grant, spin, suspend and
demotion.

### 10.4 Invariants worth asserting

1. `sum(seg.length) == node.wcet` — enforced at startup.
2. A core is reserved **xor** hosts sequential tasks.
3. One holder per resource; `resource.holder.held_resource == resource.id`.
4. Grant order follows arrival order — under Adaptive, across *both* queues.
5. `suspension_events == SUSPEND decisions + _adaptive_demotions`.
6. `suspension_overhead == α × Σ L` over charged episodes (exact only when
   demotions are zero).
7. `spin_share == 0.0` at `α = 0`; `== 1.0` at very large α.
8. FIFO results are independent of α.
9. A spinner still owns its core: `core_states[n.current_core_id].running is n`.
   The code raises `"FIFO spinner lost its core"` if not.
10. Total lock-held time on a resource equals the sum of its critical sections
    (plus charged overheads) — no overlap.

### 10.5 Common failure modes

- **`nested critical section`** — a vertex requested a second resource while
  holding one. All three protocols assume non-nested requests. Usually a
  generation bug.
- **`FIFO spinner lost its core` / `adaptive spinner lost its core`** — the
  scheduling loop released a core it should not have. Suspect a new preemption
  path that does not respect spinner non-preemptibility.
- **`LPP holder mismatch` / `adaptive resource holder mismatch`** — release
  called for a vertex that is not the holder. Suspect double release or a
  grant path that forgot to set `holder`.
- **`plan has no placement for task N`** — running the simulator with a plan
  that does not cover the task set.
- **Deadline misses appearing only in mixed mode** — look at demotions first.
- **Segment total mismatch** — decomposition added or lost work.

### 10.6 Isolating one protocol

Everything is one keyword. Same task set, same plan, change only `protocol`:

```python
plan = allocate_taskset(taskset)                      # lock-free plan
for proto in ("none", "fifo", "lpp", "adaptive"):
    r = simulate_taskset(taskset, horizon=taskset.hyperperiod,
                         protocol=proto, plan=plan,
                         suspension_alpha=alpha)
```

Handing all protocols the **same plan** is what makes the comparison fair —
only synchronization differs. Useful probes:

- `protocol="none"` — is the failure even about locking?
- `α ≤ 0.8` — Adaptive V1 must equal LPP **exactly** at the same α.
- `α > 0.8` — Adaptive V1 must equal FIFO **exactly**.

Because V1 is a static selector, *any* Adaptive result must be reproducible by
running the selected parent alone. If it is not, the bug is in the selection
path, not in the waiting behaviour. A quick check:

```python
from simulation.adaptive import AlphaOnlyPolicy
twin = "lpp" if alpha <= AlphaOnlyPolicy.ALPHA_THRESHOLD else "fifo"
# adaptive completion times must equal `twin` completion times, elementwise
```

To exercise the V2 prototype (not part of the thesis), override the policy
after construction — the runtime will never select it for you:

```python
sim = Simulator(taskset, ..., protocol="adaptive", suspension_alpha=alpha)
sim.adaptive_policy = CostBasedPolicy(alpha=alpha)   # experimental only
```

---

## 11. Current known conceptual risks / open questions

These are places where I judge the modelling to be questionable or the
semantics subtle. Several are consequential for results already produced.

### 11.1 Offload delay is never simulated — highest impact

`offload_delay` appears **only** in `allocation/`. `grep` over `simulation/`
finds no reference to offloading at all.

So an offloaded task pays `factor × CCR × C_i` in the *allocation bound* but
runs in the simulator as if the transfer were free. Any simulated response time
for an offloaded task is optimistic by construction, and the gap widens with
`offload_factor`. Allocation feasibility and observed R/D for the offloading
experiments are therefore **not** measuring the same platform.

This does not affect schedulability ratios reported from `plan.feasible`, but
it does affect every simulated `R/D` in the offloading figures. Resolving it
means deciding where a whole-task transfer should be charged at runtime —
plausibly as a release-time delay before the source vertex — which is a
modelling decision, not a bug fix.

### 11.2 `_edge_delay` is dead code under a plan

`_edge_delay` (`simulator.py:567`) returns `0.0` when
`pred.core_id == succ.core_id`. Under the plan path `node.core_id` is **never
set** — `_validate_static_mapping` only requires it when `plan is None`, and
generation never assigns it. So both sides are `None`, the comparison is true,
and intra-DAG communication is **always zero**.

That is the intended outcome for whole-task offloading (all vertices on one
server ⇒ zero communication by the specification's own rule), so the result is
correct. But it is correct *by accident of a `None == None` comparison* rather
than by an explicit statement of intent, and it will silently produce wrong
numbers the moment anyone reintroduces per-vertex mapping.

### 11.3 Suspension overhead is charged **inside** the critical section

`_charge_suspension_overhead` does
`node.remaining_segment_work += α × segment.length`, and that work sits in the
critical segment, which executes non-preemptively **while holding the lock**.

So a suspended request holds the lock for `(1+α)L` instead of `L`. This is
faithful to Jiang's `L*` inflation — his bound does treat the request as
longer. But at runtime it has a consequence the analysis does not draw
attention to: **one task's decision to suspend lengthens the blocking of every
task queued behind it.**

Measured effect: in the task sets where FIFO meets every deadline and Adaptive
does not (α=2, Baseline B, 30 sets), Adaptive's *spin* time is **higher** than
FIFO's (mean 8747 vs 7408) despite 19–35% of its requests suspending. Fewer
spinners, more spinning — because each wait got longer. Adaptive pays the
suspension overhead *and* an inflated spin bill.

Open question: should the switch cost be charged to the *suspending vertex's
own* work outside the lock, rather than to the lock-protected segment? That
would keep lock-hold time at `L` and confine the cost to the task that chose to
suspend. It would depart from `L*`, so it is a genuine modelling fork, not an
obvious correction.

### 11.4 Queue depth — RESOLVED, and the resolution was informative

*Status: fixed, then made irrelevant by the V1 freeze. Recorded because the
result is a finding, not merely a bug fix.*

The V2 prototype measured contention as `len(resource.wait_queue) + 1`, which
counts only spinners and ignores suspended waiters in `SQ`/`PQ`. On Baseline B
that undercounted true contention on 21% of decisions — input capped at 3
where real depth reached 16 — and would have flipped 7% of them. It was also
self-limiting: each suspension left `wait_queue`, shortening the queue seen by
the next arrival.

`_adaptive_queue_depth()` now counts holder + spinners + SQ + PQ. **V2 still
lost to V1 at every α** after the fix, which is what settled the design: the
limitation was never the measurement. Under V1 the value is computed for the
decision log only and influences nothing.

One approximation remains in the helper: LPP's `B`-limit refills `PQ_q` per
task, so PQ ordering need not be global arrival order. That changes *who* is
granted first, not *how many*, which is the quantity the count expresses.

### 11.5 The V2 cost model prices suspension as private, not shared

*Status: the reason V2 was rejected. Does not affect V1, which uses no cost
comparison at all — but it is the open question any future V3 must answer.*


```
spin_cost    = waiting_tasks × L    # borne by the deciding vertex
suspend_cost = α × L                # borne by everyone behind it (§11.3)
```

`spin_cost` correctly counts what the deciding vertex burns. `suspend_cost`
counts only its own `α·L`, while the real system cost is `α·L` added to the
lock-hold time and paid by all waiters behind it — roughly `α·L·waiting_tasks`.
The rule under-prices suspension by about a factor of `waiting_tasks`, exactly
in the regime where it chooses to suspend.

There is a second mismatch: suspending does not *avoid* the wait. The vertex
still waits for the queue to drain; it merely releases the processor and adds
new work. So the comparison is `waiting·L` of *possibly idle* processor time
against `α·L` of *unavoidable extra execution*. Under federated scheduling with
a dedicated cluster a spinning core often has nothing else to run, making
spinning nearly free for schedulability while the suspension charge lands
directly on the critical path.

Naively pricing the externality gives `spin iff waiting ≤ α·waiting`, which is
degenerate — which itself suggests the current cost model cannot express the
trade-off and needs reformulating (against remaining slack, or against whether
the core has other ready work) rather than rescaling.

This is the most likely explanation for Adaptive's mid-α dip below FIFO, and it
should be presented as a finding about the first-version rule, not hidden.

### 11.6 Analytical tests are vacuous at the harsh baselines

At the operating points where the *observed* protocol comparison
discriminates, Dinh's and Jiang's tests both return 0% for every task set. The
blocking bounds are far more pessimistic than measured contention. Any figure
mixing analytical and observed series needs two different baselines, and the
analytical columns must not be presented as a result when they are pinned at
zero.

### 11.7 Smaller items

- **`reserved_cores` undercounts occupancy** (§4.3). Easy to misreport.
- **Allocation order is static**, not Voudouris's dynamic re-evaluation. A
  deliberate simplification, isolated in `allocation_order`, but it means the
  allocator is not Algorithm 2.
- **`accesses_per_resource` is global, not per task** (§3.1). Easy to
  misinterpret when writing up contention levels.
- **`_adaptive_arrival` is keyed by `id(node)`.** CPython reuses `id()` after
  garbage collection. Node instances appear to be held for the run's duration,
  so this is probably safe, but it is a fragile key and a stale entry would
  silently corrupt grant order. A monotonically increasing sequence number
  would be safer.

---

## 12. Suggested reading order for a newcomer

1. `config.py` — every knob, heavily commented with provenance.
2. `model/task.py`, `model/segment.py` — the data.
3. `generation/resources.py` — the clearest small example of the project's
   `[PAPER]`/`[PROJECT]` style.
4. `allocation/homogeneous.py` — the best-documented derivation in the repo.
5. `simulation/adaptive.py` — short, self-contained, and the project's actual
   contribution. Read `AlphaOnlyPolicy` (V1, final); the EXPERIMENTAL section
   at the bottom is the rejected V2 prototype and can be skipped.
6. `simulator.py::_enter_fifo_segment`, then `_enter_lpp_segment`, then
   `_enter_adaptive_segment` — in that order; the third only makes sense after
   the first two.
7. `tests/test_adaptive.py` — the equivalence tests are the clearest executable
   specification of what the protocols are supposed to do.
8. `thesis_figures.py` — the final experiments, with every baseline and sweep
   documented at the top and mirrored into `results/experiment_summary.md`.

---

## 13. Documentation inconsistencies found

Flagged rather than silently corrected.

1. ~~**`characterize_protocols.py`** claimed the runtime does not charge
   context-switch time, which stopped being true once the aligned α model
   landed.~~ **RESOLVED BY DELETION** — the script, and the stale
   `results_protocols.txt` / `results_adaptive.txt` it produced, were removed
   in the cleanup pass. Their recorded numbers predate the aligned model and
   should not be cited.

2. ~~**`results_adaptive.txt`** was saturated at 100% everywhere.~~
   **RESOLVED BY DELETION.**

3. *(placeholder kept so later item numbers still line up with the original
   audit.)*

4. **`analysis/lpp.py:71-74`** explains `(1+α)` as "a suspending request pays
   two context switches". The formula and the runtime agree — `(1+α)L` total —
   so this is consistent, but the phrase "two context switches" against a
   single `α` term reads as a factor-of-two discrepancy on a quick skim. It is
   describing Jiang's lumping of the round trip into one term.

5. **`simulator.py` still accepts `adaptive_context_switch` and
   `adaptive_resume` and silently ignores them.** The two scripts that
   passed them (`characterize_protocols.py`, `inspect_adaptive.py`) have been
   deleted, so nothing in the tree relies on the dead parameters now — but
   the arguments remain in the signature and would still be accepted and
   ignored if a future caller passed them.

6. **`config.py:129-139`** documents `context_switch` as "Cost of one context
   switch, paid twice whenever a request suspends, so it is charged by POMIP".
   That is the POMIP path and is unrelated to the α model, but the overlapping
   vocabulary — and the separate `adaptive_context_switch` field just below at
   `config.py:149` — makes three similarly-named knobs, only one of which
   (`suspension_alpha`, which is *not* a `Config` field at all) actually drives
   the current model.

7. **Stale figure names.** `figures/superseded/` still holds output of the
   now-deleted `charts.py` / `final_charts.py`, whose numbering collides with
   the final set — for example `fig1_federated_baseline` against the final
   `fig1_federated_load`. The final six are the only files directly in
   `figures/`; a README in `superseded/` repeats the warning. The images were
   kept even though the scripts producing them were not.

8. ~~**`final_charts.py` is superseded but still runnable.**~~ **DELETED** in
   the cleanup pass. `thesis_figures.py` is now the only figure script.

---

## 14. What the V1 freeze changed

For anyone comparing this document against an earlier revision:

| area | before | after the freeze |
|---|---|---|
| Adaptive rule | `SPIN iff waiting_tasks ≤ α` (cost comparison) | `SUSPEND iff α ≤ 0.8, else SPIN` (static selector) |
| Decision input | queue depth + α + `L` | α only |
| Mode mixing | possible within one run | never — 0% or 100% spin |
| Demotion | reachable | unreachable (semantics unchanged) |
| Version switch | `ACTIVE_POLICY` in `adaptive.py` | removed; V1 constructed directly |
| V2 | active policy | isolated under EXPERIMENTAL, never constructed |
| Final figures | `final_charts.py` (now deleted) | `thesis_figures.py` |

**Nothing in FIFO, LPP, the `L* = (1+α)L` overhead model, allocation, workload
or resource generation, offloading, or the simulator's scheduling semantics
was changed by the freeze.** Verified: V1 semantics at nine α values invariant
across queue depths and section lengths; FIFO completion times byte-identical
across α ∈ {0, 0.5, 1, 4, 10⁶}; zero WCET-decomposition violations; the
edge-speed figure reproduces its previously validated values exactly.

Test suite after the freeze: **361 passed, 6 skipped** (the six skips are V2
runtime tests, which cannot run against a runtime that never builds V2).

---

## 15. Cleanup pass — what was deleted

A cleanup removed ~8,900 lines of dead code. Nothing in the live pipeline
changed: the core library (`model/`, `generation/`, `allocation/`,
`analysis/`, `simulation/`), `tests/`, `thesis_figures.py`, `experimental/`,
`figures/` and `results/` are untouched apart from six unused type imports.

**Deleted, with reasons:**

| removed | lines | why |
|---|---|---|
| `charts.py`, `final_charts.py`, `platform_charts.py` | 3,384 | superseded figure scripts; `thesis_figures.py` is the only one that produces the thesis figures |
| `characterize.py`, `characterize_protocols.py`, `adaptive_charts.py` | 1,271 | pre-V1 characterization studies; their recorded conclusions predate the aligned α model and were already flagged as misleading in §13 |
| `experiments.py` | 454 | the original baseline experiments; the validated baselines they established now live in `thesis_figures.py` |
| `inspect_*.py` (6 files) | 1,312 | ad-hoc debugging scratch scripts |
| `mapping/` (5 modules) | 1,555 | the node-level HEFT layer. Dead since the whole-task architecture revision — nothing in the core library or live tests imported it |
| `tests/test_mapping.py` | 941 | tested only the deleted `mapping/` package |
| `results_protocols.txt`, `results_adaptive.txt` | — | stale recorded outputs, produced before the aligned α model; §13 items 1–2 |
| project `__pycache__`, `.pytest_cache` | — | regenerable |

**Deliberately kept, despite being unused by the thesis:**

- `experimental/` — the Adaptive V2 study. Retained for reproducibility, as
  the V2 freeze required; referenced by §6.6 and by both companion documents.
- `CostBasedPolicy` (Adaptive V2) — retained under the EXPERIMENTAL banner in
  `simulation/adaptive.py`; deleting it would break §6.6's account of why V2
  was rejected.
- `simulation/msrp.py`, `simulation/pomip.py` — MSRP is the protocol named in
  the original specification's title, and both remain selectable; removing
  them would discard implemented scope rather than dead code.
- `figures/superseded/` — the images outlive the scripts that made them.

**Test suite after cleanup: 345 passed, 6 skipped** (down from 361 passed
purely because `test_mapping.py` went with `mapping/`).

