"""
Appendix / debug data collection. MEASUREMENT ONLY - no mechanism modified.

Covers what results/final/sync_records.json does not already hold:
  S4  per-decision logs (explainability examples)
  S7  per-decision logs (queue depth vs decision)
  S8  contention x alpha  (alpha = 1.0 already exists in results/final)
  G1  n_r sweep      G2  task-count sweep      G3  core-count sweep

Writes only to results/eval/.
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import thesis_figures as tf
from config import Config
from generation import generate_taskset
from allocation import allocate_taskset
from simulation import Simulator

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "eval"

SYNC_BASE = dict(tf.BASE_B); SYNC_BASE["csp"] = 0.10
SEEDS = list(range(1, 101))
PROTOCOLS = ["fifo", "lpp", "v1", "v2"]


def build(seed, **over):
    settings = dict(SYNC_BASE); settings.update(over)
    taskset = generate_taskset(Config(seed=seed, **settings))
    return taskset, allocate_taskset(taskset)


def usable(taskset, plan):
    return getattr(plan, "feasible", True) and all(
        t.id in plan.placements for t in taskset.tasks)


def run(taskset, plan, protocol, alpha, keep_decisions=False):
    kind = "adaptive" if protocol in ("v1", "v2") else protocol
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol=kind, plan=plan,
        suspension_alpha=alpha,
        adaptive_policy_version="v2-cahl" if protocol == "v2" else "v1")
    result = sim.run(); log = sim.adaptive_log
    row = dict(protocol=protocol, alpha=alpha,
               schedulable=int(not any(j.deadline_missed for j in result.jobs)),
               decisions=log.total, spins=log.spins, suspends=log.suspends,
               demoted=log.demoted, forced_demotions=log.forced_demotions)
    if keep_decisions:
        row["decision_log"] = [
            dict(t=round(d.time, 3), resource=d.resource_id, depth=d.number_ahead,
                 holder_remaining=round(d.holder_remaining, 3),
                 cs=round(d.critical_section, 3),
                 mean_cs=round(d.mean_cs_length, 3),
                 wait=round(d.estimated_wait, 3),
                 spin_cost=round(d.spin_cost, 3),
                 suspend_cost=round(d.suspend_cost, 3),
                 mode=d.mode.value, demoted=d.forced_demotion)
            for d in log.decisions]
    return row


def sweep(name, param, values, alphas, seeds, **fixed):
    """Identical task set and allocation plan handed to every protocol."""
    rows, started = [], time.time()
    for value in values:
        kept = 0
        for seed in seeds:
            over = dict(fixed); over[param] = value
            try:
                taskset, plan = build(seed, **over)
            except Exception:
                continue
            if not usable(taskset, plan):
                continue
            kept += 1
            fifo = run(taskset, plan, "fifo", 0.0)
            for alpha in alphas:
                for protocol in PROTOCOLS:
                    row = (dict(fifo, alpha=alpha) if protocol == "fifo"
                           else run(taskset, plan, protocol, alpha))
                    rows.append({**{param: value, "seed": seed}, **row})
        print(f"  {name} {param}={value}: {kept}/{len(seeds)} usable, "
              f"{len(rows)} rows ({time.time()-started:.0f}s)", flush=True)
    json.dump(rows, open(RESULTS / f"{name}.json", "w"))
    print(f"{name} -> results/eval/{name}.json", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    RESULTS.mkdir(parents=True, exist_ok=True)

    if what in ("decisions", "all"):
        rows, started = [], time.time()
        for alpha in (0.5, 1.0, 3.0):
            for seed in range(1, 21):
                taskset, plan = build(seed, accesses_per_resource=80)
                if not usable(taskset, plan):
                    continue
                rows.append({**run(taskset, plan, "v2", alpha,
                                   keep_decisions=True), "seed": seed})
            print(f"  decisions alpha={alpha} ({time.time()-started:.0f}s)",
                  flush=True)
        json.dump(rows, open(RESULTS / "decisions.json", "w"))
        print(f"decisions: {sum(len(r['decision_log']) for r in rows)} logged",
              flush=True)

    if what in ("s8", "all"):
        sweep("s8_contention_alpha", "accesses_per_resource",
              [10, 30, 50, 80, 150], [0.5, 3.0], SEEDS)

    if what in ("s1b", "all"):
        # S1b: the same contention sweep at CSP = 0.20, the regime in which
        # the system is actually stressed. At CSP = 0.10 every protocol stays
        # above 95% and the sweep does not discriminate.
        sweep("s1b_contention_csp020", "accesses_per_resource",
              [10, 30, 50, 80, 150], [1.0], SEEDS, csp=0.20)

    if what in ("gaps", "all"):
        sweep("g1_resources", "num_resources", [2, 4, 6, 8], [1.0], SEEDS,
              accesses_per_resource=80)
        sweep("g2_tasks", "num_tasks", [4, 6, 8], [1.0], SEEDS,
              accesses_per_resource=80)
        sweep("g3_cores", "num_cores", [4, 8, 16, 32], [1.0], SEEDS,
              accesses_per_resource=80)
