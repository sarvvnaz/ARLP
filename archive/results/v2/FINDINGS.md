# Adaptive V2 — Contention-Aware Hybrid Lock: evaluation findings

`[PROJECT — EXPERIMENTAL]` Heuristic runtime protocol, no published blocking
analysis. Protocol implementation FROZEN; this document reports measurements
only. Nothing here was used to tune the decision equation.

**Grid.** 100 task sets x critical-section share {0.1, 0.2, 0.3} x requests
per resource {40, 80, 160} x alpha {0, 0.5, 1, 2, 3, 5} x {FIFO, LPP,
Adaptive V1, Adaptive V2} = 21,600 simulations, 18.6 min. All 900 task sets
were feasible. Identical task sets, seeds and allocation plans across
protocols. Raw records: `records.json`; per-cell means: `summary.csv`.

## 1. V2 adapts, and differs from V1 in kind

Policy spin ratio at 80 requests/resource, critical-section share 0.1:

| alpha | 0 | 0.5 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|---|
| Adaptive V1 | 0% | 0% | 100% | 100% | 100% | 100% |
| Adaptive V2 | 0% | 20.3% | 33.8% | 49.5% | 58.0% | 67.7% |

V1 is a step at its 0.8 threshold; V2 is continuous. Every intermediate value
is a mix of per-request decisions inside a single run.

## 2. The effective spin ratio confirms it

Forced demotions convert some spinners into suspenders after the decision.
They are counted separately and never folded into the policy ratio. The gap
is small: at 80 requests/resource, 33.8% policy vs 32.5% effective at
alpha = 1, widening to 67.7% vs 65.0% at alpha = 5. At 160 requests/resource
the gap reaches 62.5% vs 57.0%, with 24.2 demotions per task set.

## 3. Alpha dominates; contention is a secondary modifier

Policy spin ratio, critical-section share 0.1:

| requests/resource | 40 | 80 | 160 | mean queue depth |
|---|---|---|---|---|
| alpha = 0.5 | 25.0% | 20.3% | 17.0% | 0.42 → 1.95 |
| alpha = 1   | 39.7% | 33.8% | 29.4% | 0.41 → 1.96 |
| alpha = 3   | 62.2% | 58.0% | 52.8% | 0.39 → 2.04 |

A fourfold increase in requests moves the spin ratio by 6-10 points; changing
alpha moves it by 40+. The mechanism figure explains why: when a request is
of average length the critical-section scale cancels from both sides of the
comparison, leaving alpha as the dominant term.

## 4. Where adaptation helps, and where suspension cost dominates

Schedulable task sets, 80 requests per resource:

| critical-section share | alpha | FIFO | LPP | V1 | V2 |
|---|---|---|---|---|---|
| 0.1 | 1 | 99% | 82% | 99% | **100%** |
| 0.1 | 3 | 99% | 1% | 99% | 96% |
| 0.1 | 5 | 99% | 0% | 99% | 94% |
| 0.2 | 0 | 40% | 65% | 65% | **73%** |
| 0.2 | 1 | 40% | 1% | 40% | 26% |
| 0.2 | 5 | 40% | 0% | 40% | 3% |
| 0.3 | any | 2% | 0% | 2% | 0-6% |

**V2 beats both baselines** at short critical sections and moderate alpha,
and at zero overhead with longer ones. **V2 falls below fixed spinning** once
the critical-section share reaches 0.2 with a real alpha.

Mechanism, from the bottom row of Figure D (V2, alpha = 1): suspension
episodes per task set rise 105 → 230 → 255 across the three critical-section
shares, the added lock-held time rises 0.6k → 2.9k → 5.8k, and the share of
jobs missing a deadline rises 0% → 31% → 97%, against FIFO's 0% → 15% → 62%.
The spin ratio itself stays near 27% throughout, so this is NOT decision
degeneracy: it is that each suspension pays alpha*L inside the critical
section, and at these queue depths that cost propagates to every request
behind it. A minority of suspensions is enough.

## 5. An incidental result about the queue discipline

At alpha = 0 both V2 and LPP suspend every request, so the only difference is
the queue discipline. At a critical-section share of 0.2, V2 schedules 73% of
task sets against LPP's and V1's 65%. V2's single FIFO queue without the
B-limit therefore outperforms LPP's SQ/PQ staging under zero overhead. This
was not a design goal and deserves separate study before being claimed.

## 6. Correctness

408 tests pass, unchanged. Across 189 continuously instrumented runs there
were no deadlocks, no stranded requests, no spinner without a processor, no
suspended vertex holding one, and no granted holder parked behind a
non-holder. Every logged decision reproduces its own outcome from its own
recorded inputs (asserted before the example table is written).

## 7. Limitations

- The `(1 + number_ahead)` penalty is not strong enough to prevent the
  propagation described in §4; strengthening it is a protocol change and was
  deliberately NOT made.
- `mean_cs_length` is a static per-resource mean, so a request whose own
  critical section is far from that mean is judged against a poor predictor.
- No utilization axis: at `u_norm` 0.7 and above this configuration produces
  no feasible allocations, so severity was varied through contention and
  critical-section share instead.
