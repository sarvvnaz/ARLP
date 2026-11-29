"""
Final thesis figure set.

Research mechanisms are FROZEN: this script only measures and plots. It never
modifies task/DAG generation, allocation, federated scheduling, FIFO, LPP,
Adaptive V1, Adaptive V2, suspension-overhead semantics, queue semantics or
simulator scheduling. It writes only to results/final/ and figures/final/;
results/v2/, figures/v2/ and thesis_figures.py are left untouched as
provenance material.

    python final_thesis_figures.py smoke     tiny grid, sanity only
    python final_thesis_figures.py collect   full synchronization grid
    python final_thesis_figures.py figures   draw everything from saved data
    python final_thesis_figures.py all

PROVENANCE OF THE FOUR MECHANISMS
    FIFO spin       [PAPER] parent mechanism, primarily Dinh et al.
    LPP suspension  [PAPER] parent mechanism, Jiang et al.
    Adaptive V1     [PROJECT] global, configuration-level overhead-aware
                    selector (alpha <= 0.8 -> suspend, else spin)
    Adaptive V2     [PROJECT - EXPERIMENTAL] runtime, per-blocked-request
                    contention-aware hybrid protocol. No published blocking
                    theorem; results are empirical observed schedulability.

METRIC VOCABULARY - never mixed
    allocation feasibility    the mapper found a feasible placement
    observed schedulability   simulated task sets with ZERO deadline misses
    (analytical schedulability from blocking tests is not reported here)
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Style, Wilson intervals and curve helpers come from the validated figure
# script so the final figures match the existing thesis look exactly. The
# module is imported READ-ONLY and is never written to.
import thesis_figures as tf
from thesis_figures import BASE_B, bars, curve, pct_axis, wilson

from config import Config
from generation import generate_taskset
from allocation import allocate_taskset
from simulation import Simulator


HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures" / "final"
RESULTS = HERE / "results" / "final"

SETS = 100
SEEDS = list(range(1, SETS + 1))

# ---------------------------------------------------------------------
# Synchronization baseline.
#
# Baseline B as established in thesis_figures.py, with ONE deliberate,
# documented change: CSP 0.15 -> 0.10. This is the primary SHORT
# critical-section operating point for the protocol comparison. It is not
# the old Baseline-B value, and it is not chosen to hide the high-CSP
# limitation, which is reported in the appendix figure. It is chosen so the
# spin/suspend trade-off is actually live rather than putting every
# suspension-based protocol on the floor.
# ---------------------------------------------------------------------
SYNC_BASE = dict(BASE_B)
SYNC_BASE["csp"] = 0.10

SYNC_ALPHA = 1.0
SWEEP_REQUESTS = [10, 30, 50, 80, 150]
SWEEP_ALPHA = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
SWEEP_CSP = [0.10, 0.20, 0.30]
FIXED_REQUESTS = 80

PROTOCOLS = ["fifo", "lpp", "v1", "v2"]
LABEL = {
    "fifo": "FIFO",
    "lpp": "LPP",
    "v1": "Adaptive V1",
    "v2": "Adaptive V2",
}
# One identity per protocol, held constant across every synchronization
# figure: colour + marker + dash, so the figures survive grayscale printing.
SYNC_STYLE = {
    "fifo": dict(color="#1f4e9c", marker="o", linestyle="-"),
    "lpp": dict(color="#c1440e", marker="s", linestyle="--"),
    "v1": dict(color="#1b7f4b", marker="^", linestyle="-."),
    "v2": dict(color="#6a3d9a", marker="D", linestyle="-"),
}


def sync_curve(ax, xs, ys, protocol, yerr=None):
    style = SYNC_STYLE[protocol]
    if yerr is not None:
        ax.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor=style["color"],
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.55,
                    zorder=2)
    ax.plot(xs, ys, label=LABEL[protocol], markeredgewidth=0.8,
            markerfacecolor="white", zorder=3, **style)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"    figures/final/{name}.pdf  .png")


def write_csv(name, rows, fields):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    print(f"    results/final/{name}.csv")


def write_json(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{name}_config.json", "w") as handle:
        json.dump(payload, handle, indent=2)


def write_caption(name, text):
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(FIGURES / f"{name}_caption.txt", "w") as handle:
        handle.write(" ".join(text.split()) + "\n")


# =====================================================================
# Synchronization experiment
#
# Every protocol receives the IDENTICAL generated task set, the identical
# resource decomposition and the identical lock-free allocation plan. The
# workload is built once per (sweep point, seed) and handed to all four
# protocols, so no protocol can influence generation or allocation.
# =====================================================================

def build(seed: int, **overrides):
    settings = dict(SYNC_BASE)
    settings.update(overrides)
    taskset = generate_taskset(Config(seed=seed, **settings))
    plan = allocate_taskset(taskset)
    return taskset, plan


def usable(taskset, plan) -> bool:
    if not getattr(plan, "feasible", True):
        return False
    return all(task.id in plan.placements for task in taskset.tasks)


def simulate(taskset, plan, protocol: str, alpha: float) -> dict:
    kind = "adaptive" if protocol in ("v1", "v2") else protocol
    version = "v2-cahl" if protocol == "v2" else "v1"

    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol=kind, plan=plan,
        suspension_alpha=alpha, adaptive_policy_version=version,
    )
    result = sim.run()
    log = sim.adaptive_log

    return dict(
        protocol=protocol,
        alpha=alpha,
        schedulable=int(not any(job.deadline_missed for job in result.jobs)),
        decisions=log.total,
        spins=log.spins,
        suspends=log.suspends,
        demoted=log.demoted,
        forced_demotions=log.forced_demotions,
    )


def collect(seeds: List[int], tag: str = "sync_records") -> List[dict]:
    """One raw record per (sweep point, seed, protocol, alpha)."""

    RESULTS.mkdir(parents=True, exist_ok=True)
    records: List[dict] = []
    started = time.time()

    def add(point: dict, taskset, plan, alphas):
        # FIFO never suspends, so its schedule is alpha-invariant. This is
        # asserted by tests/test_adaptive.py::test_req2_fifo_is_unaffected_by
        # _alpha, so it is simulated once and the reference line is then
        # written out at every alpha value.
        fifo = simulate(taskset, plan, "fifo", 0.0)

        for alpha in alphas:
            for protocol in PROTOCOLS:
                row = (
                    dict(fifo, alpha=alpha)
                    if protocol == "fifo"
                    else simulate(taskset, plan, protocol, alpha)
                )
                records.append({**point, **row})

    # ---- sweep 1: contention, at the fixed alpha -------------------
    for requests in SWEEP_REQUESTS:
        for seed in seeds:
            taskset, plan = build(seed, accesses_per_resource=requests)
            if not usable(taskset, plan):
                continue
            add(
                dict(sweep="requests", requests=requests,
                     csp=SYNC_BASE["csp"], seed=seed),
                taskset, plan, [SYNC_ALPHA],
            )
        print(f"  requests={requests}: {len(records)} records "
              f"({time.time()-started:.0f}s)", flush=True)

    # ---- sweep 2: suspension overhead, at the fixed workload -------
    for seed in seeds:
        taskset, plan = build(seed, accesses_per_resource=FIXED_REQUESTS)
        if not usable(taskset, plan):
            continue
        add(
            dict(sweep="alpha", requests=FIXED_REQUESTS,
                 csp=SYNC_BASE["csp"], seed=seed),
            taskset, plan, SWEEP_ALPHA,
        )
    print(f"  alpha sweep done: {len(records)} records "
          f"({time.time()-started:.0f}s)", flush=True)

    # ---- sweep 3: critical-section share (appendix) ----------------
    for csp in SWEEP_CSP:
        for seed in seeds:
            taskset, plan = build(
                seed, accesses_per_resource=FIXED_REQUESTS, csp=csp,
            )
            if not usable(taskset, plan):
                continue
            add(
                dict(sweep="csp", requests=FIXED_REQUESTS, csp=csp,
                     seed=seed),
                taskset, plan, [SYNC_ALPHA],
            )
        print(f"  csp={csp}: {len(records)} records "
              f"({time.time()-started:.0f}s)", flush=True)

    with open(RESULTS / f"{tag}.json", "w") as handle:
        json.dump(records, handle)

    print(f"\n{len(records)} raw records in "
          f"{(time.time()-started)/60:.1f} min -> results/final/{tag}.json")
    return records


def load(tag: str = "sync_records") -> List[dict]:
    with open(RESULTS / f"{tag}.json") as handle:
        return json.load(handle)


def pick(records, **criteria):
    out = records
    for key, value in criteria.items():
        out = [r for r in out if r[key] == value]
    return out


def schedulability(rows):
    ok = sum(r["schedulable"] for r in rows)
    return wilson(ok, len(rows)) if rows else (float("nan"), 0.0, 100.0)


def spin_pct(rows):
    total = sum(r["decisions"] for r in rows)
    if not total:
        return float("nan")
    return 100.0 * sum(r["spins"] for r in rows) / total


def effective_spin_pct(rows):
    total = sum(r["decisions"] for r in rows)
    if not total:
        return float("nan")
    return 100.0 * sum(r["spins"] - r["demoted"] for r in rows) / total


# =====================================================================
# Figure 1 - federated scheduling under increasing load
# Reuses the validated Baseline-A dataset; no re-simulation.
# =====================================================================

def figure1():
    source = HERE / "results" / "fig1_federated_load.csv"
    rows = list(csv.DictReader(open(source)))

    xs = [float(r["u_norm"]) for r in rows]
    alloc = [wilson(int(r["alloc_ok"]), int(r["generated"])) for r in rows]
    sim = [wilson(int(r["sim_ok"]), int(r["sim_runs"])) for r in rows]
    identical = all(r["alloc_ok"] == r["sim_ok"] for r in rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax = axes[0]
    curve(ax, xs, [p for p, _, _ in alloc], "alloc", "Allocation feasibility",
          yerr=bars(alloc))
    if not identical:
        curve(ax, xs, [p for p, _, _ in sim], "observed",
              "Observed schedulability", yerr=bars(sim))
        ax.legend(loc="lower left")
    pct_axis(ax, "Task sets with a feasible placement")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_title("(a) Allocation feasibility", fontsize=9)

    ax = axes[1]
    ax.plot(xs, [float(r["procs_per_task"]) for r in rows],
            color="#1f4e9c", marker="o", markerfacecolor="white",
            markeredgewidth=0.8)
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_ylabel("Mean processors per task")
    ax.set_ylim(bottom=0)
    ax.set_title("(b) Cluster size demanded", fontsize=9)

    fig.tight_layout()
    save(fig, "fig1_federated_load")

    write_csv("fig1_federated_load", rows, list(rows[0].keys()))
    write_json("fig1_federated_load", dict(
        baseline="A", source=str(source.relative_to(HERE)),
        fixed=dict(num_cores=16, num_tasks=4, heavy_only=True, csp=0.1,
                   edge_servers=0, locking="none"),
        swept="u_norm", task_sets=SETS, seeds="1..100",
        metric="allocation feasibility (%)",
        observed_equals_allocation=identical,
    ))
    write_caption("fig1_federated_load", f"""
        Figure 1. Federated allocation under increasing computational demand.
        RESEARCH QUESTION: how does federated allocation behave as demand
        approaches the available processor capacity? SWEPT: normalized
        utilization U_norm. FIXED (Baseline A): 16 local processors, 4 heavy
        DAG tasks, CSP = 0.1, no edge servers, no locking. 100 task sets per
        point, seeds 1-100. METRIC: allocation feasibility, the fraction of
        generated task sets for which the mapper finds a feasible placement;
        error bars are 95% Wilson score intervals. Panel (b) reports the mean
        number of processors each task's cluster demands.
        {"Observed schedulability (zero deadline misses in simulation) is identical to allocation feasibility at every point, so it is not plotted separately."
         if identical else
         "Observed schedulability (zero deadline misses in simulation) is plotted alongside it."}
        """)
    return rows, identical


# =====================================================================
# Figure 2 - whole-task edge offloading
# Reuses the validated dataset; allocation feasibility is the metric.
# =====================================================================

def figure2():
    source = HERE / "results" / "fig5_edge_offloading.csv"
    rows = list(csv.DictReader(open(source)))
    xs = [float(r["u_norm"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax = axes[0]
    for arm, label in (("local", "Local only"), ("edge", "Local + Edge")):
        w = [
            wilson(int(r[f"{arm}_alloc_ok"]), int(r[f"{arm}_generated"]))
            for r in rows
        ]
        curve(ax, xs, [p for p, _, _ in w], arm, label, yerr=bars(w))
    pct_axis(ax, "Task sets with a feasible placement")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.legend(loc="lower left")
    ax.set_title("(a) Allocation feasibility", fontsize=9)

    ax = axes[1]
    ax.plot(xs, [float(r["pct_offloaded"]) for r in rows],
            color="#c1440e", marker="s", markerfacecolor="white",
            markeredgewidth=0.8)
    pct_axis(ax, "Tasks placed on an edge server")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_title("(b) Offloaded share, Local + Edge", fontsize=9)

    fig.tight_layout()
    save(fig, "fig2_edge_offloading")

    write_csv("fig2_edge_offloading", rows, list(rows[0].keys()))
    write_json("fig2_edge_offloading", dict(
        baseline="C", source=str(source.relative_to(HERE)),
        fixed=dict(local_cores=8, num_tasks=4, edge_servers=2,
                   cores_per_edge_server=8, edge_speed=2.0,
                   offload_factor=0.25, csp=0.1),
        swept="u_norm", task_sets=SETS, seeds="1..100",
        metric="allocation feasibility (%)",
        note="runtime transfer delay is not modelled by the simulator, so "
             "runtime R/D and runtime schedulability are deliberately not "
             "reported for this figure",
    ))
    write_caption("fig2_edge_offloading", """
        Figure 2. Benefit of whole-task edge offloading. RESEARCH QUESTION:
        does access to faster edge processors expand the workload range for
        which a feasible whole-task placement exists? SWEPT: normalized
        utilization U_norm. FIXED (Baseline C): 8 local processors, 4 tasks,
        2 edge servers of 8 processors, edge speed 2.0, offload factor 0.25,
        CSP = 0.1. Both arms receive the identical generated workload at each
        seed. 100 task sets per point, seeds 1-100. METRIC: allocation
        feasibility, the fraction of task sets for which the mapper finds a
        feasible placement; error bars are 95% Wilson score intervals. This
        is allocation feasibility, NOT observed schedulability: the simulator
        does not model network transfer delay, so the claim supported here is
        that whole-task edge offloading expands the set of workloads for
        which the mapper finds a feasible placement. It does not establish
        end-to-end network-aware schedulability.
        """)
    return rows


# =====================================================================
# Figure 3 - synchronization under increasing contention
# =====================================================================

def figure3(records):
    rows = pick(records, sweep="requests")

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    table = []

    for protocol in PROTOCOLS:
        triples = [
            schedulability(pick(rows, requests=r, protocol=protocol))
            for r in SWEEP_REQUESTS
        ]
        sync_curve(ax, SWEEP_REQUESTS, [p for p, _, _ in triples], protocol,
                   yerr=bars(triples))
        for requests, (p, lo, hi) in zip(SWEEP_REQUESTS, triples):
            table.append(dict(requests=requests, protocol=LABEL[protocol],
                              schedulability_pct=round(p, 2),
                              ci_low=round(lo, 2), ci_high=round(hi, 2),
                              task_sets=len(pick(rows, requests=requests,
                                                 protocol=protocol))))

    pct_axis(ax, "Observed schedulability")
    ax.set_xlabel("Requests per resource")
    ax.set_xscale("log")
    ax.set_xticks(SWEEP_REQUESTS)
    ax.set_xticklabels([str(v) for v in SWEEP_REQUESTS])
    ax.minorticks_off()
    ax.legend(loc="lower left")

    fig.tight_layout()
    save(fig, "fig3_sync_contention")

    write_csv("fig3_sync_contention", table,
              ["requests", "protocol", "schedulability_pct", "ci_low",
               "ci_high", "task_sets"])
    write_json("fig3_sync_contention", dict(
        baseline="B with CSP changed from 0.15 to 0.10",
        fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5, num_resources=4,
                   csp=0.10, alpha=SYNC_ALPHA, edge_servers=0),
        swept="accesses_per_resource", values=SWEEP_REQUESTS,
        task_sets=SETS, seeds="1..100",
        metric="observed schedulability (zero deadline misses)",
        raw="results/final/sync_records.json",
    ))
    write_caption("fig3_sync_contention", """
        Figure 3. Effect of shared-resource contention on schedulability.
        RESEARCH QUESTION: how do fixed and adaptive synchronization
        mechanisms respond as shared-resource contention increases? SWEPT:
        requests per resource. FIXED: 16 processors, 4 heavy DAG tasks,
        U_norm = 0.5, 4 shared resources, CSP = 0.10, suspension-overhead
        ratio alpha = 1.0, no edge servers. CSP = 0.10 is the primary
        short-critical-section operating point of this comparison; the old
        Baseline B used CSP = 0.15, and sensitivity to larger CSP is reported
        separately in the appendix figure. 100 task sets per point, seeds
        1-100. All four protocols receive the identical generated task set,
        the identical resource decomposition and the identical lock-free
        allocation plan, so no protocol influences generation or allocation.
        METRIC: observed schedulability, the fraction of task sets with zero
        deadline misses in simulation; error bars are 95% Wilson score
        intervals. FIFO spin is a paper-based parent mechanism (primarily
        Dinh et al.) and LPP suspension is a paper-based parent mechanism
        (Jiang et al.); Adaptive V1 [PROJECT] is a global overhead-aware
        selector and Adaptive V2 [PROJECT - EXPERIMENTAL] is a runtime
        per-request contention-aware hybrid protocol with no published
        blocking theorem, so its results are empirical observed
        schedulability only.
        """)
    return table


# =====================================================================
# Figure 4 - adaptation to suspension overhead (the contribution figure)
# =====================================================================

def figure4(records):
    rows = pick(records, sweep="alpha")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    table = []

    # ---- (a) protocol performance --------------------------------
    ax = axes[0]
    for protocol in PROTOCOLS:
        triples = [
            schedulability(pick(rows, alpha=a, protocol=protocol))
            for a in SWEEP_ALPHA
        ]
        sync_curve(ax, SWEEP_ALPHA, [p for p, _, _ in triples], protocol,
                   yerr=bars(triples))

    pct_axis(ax, "Observed schedulability")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(SWEEP_ALPHA)
    ax.set_xlim(-0.25, 5.25)
    ax.legend(loc="lower left")
    ax.set_title("(a) Protocol performance", fontsize=9)

    # ---- (b) adaptation mechanism --------------------------------
    ax = axes[1]
    ax.axhline(100, color=SYNC_STYLE["fifo"]["color"], linewidth=1.2,
               linestyle=":", zorder=1, label="FIFO reference (always spins)")
    ax.axhline(0, color=SYNC_STYLE["lpp"]["color"], linewidth=1.2,
               linestyle=":", zorder=1, label="LPP reference (always suspends)")

    for protocol in ("v1", "v2"):
        ys = [spin_pct(pick(rows, alpha=a, protocol=protocol))
              for a in SWEEP_ALPHA]
        sync_curve(ax, SWEEP_ALPHA, ys, protocol)

    pct_axis(ax, "Blocked requests choosing SPIN")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(SWEEP_ALPHA)
    ax.set_xlim(-0.25, 5.25)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(x) for x in (
        "FIFO reference (always spins)", LABEL["v2"], LABEL["v1"],
        "LPP reference (always suspends)")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower right", fontsize=7.4)
    ax.set_title("(b) Adaptation mechanism", fontsize=9)

    fig.tight_layout()
    save(fig, "fig4_adaptive_alpha")

    for alpha in SWEEP_ALPHA:
        entry = dict(alpha=alpha)
        for protocol in PROTOCOLS:
            subset = pick(rows, alpha=alpha, protocol=protocol)
            p, lo, hi = schedulability(subset)
            entry[f"{protocol}_sched_pct"] = round(p, 2)
            entry[f"{protocol}_ci_low"] = round(lo, 2)
            entry[f"{protocol}_ci_high"] = round(hi, 2)
            if protocol in ("v1", "v2"):
                entry[f"{protocol}_spin_pct"] = round(spin_pct(subset), 2)
                entry[f"{protocol}_effective_spin_pct"] = round(
                    effective_spin_pct(subset), 2)
        table.append(entry)

    write_csv("fig4_adaptive_alpha", table, list(table[0].keys()))
    write_json("fig4_adaptive_alpha", dict(
        baseline="B with CSP changed from 0.15 to 0.10",
        fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5, num_resources=4,
                   csp=0.10, accesses_per_resource=FIXED_REQUESTS,
                   edge_servers=0),
        swept="alpha", values=SWEEP_ALPHA, task_sets=SETS, seeds="1..100",
        metric="observed schedulability (zero deadline misses); "
               "policy spin ratio = share of blocked requests choosing SPIN",
        fifo_alpha_invariance="FIFO never suspends, so it is simulated once "
                              "per workload and replicated across alpha; "
                              "asserted by test_req2_fifo_is_unaffected_by_alpha",
        raw="results/final/sync_records.json",
    ))
    write_caption("fig4_adaptive_alpha", """
        Figure 4. Adaptation to suspension overhead. RESEARCH QUESTION: does
        Adaptive V2 perform genuinely per-request adaptation, and how does
        that differ from Adaptive V1's global protocol selection? SWEPT: the
        suspension-overhead ratio alpha, a dimensionless quantity from
        Jiang's model in which one suspension inflates a critical section
        from L to (1 + alpha) L. FIXED: 16 processors, 4 heavy DAG tasks,
        U_norm = 0.5, 4 shared resources, 80 requests per resource,
        CSP = 0.10, no edge servers. 100 task sets per point, seeds 1-100;
        all four protocols receive the identical task set, resource
        decomposition and lock-free allocation plan. PANEL (a) METRIC:
        observed schedulability, the fraction of task sets with zero deadline
        misses; error bars are 95% Wilson score intervals. FIFO never
        suspends and is therefore alpha-invariant. PANEL (b) METRIC: policy
        spin ratio, the percentage of blocked requests that chose to spin.
        FIFO and LPP are drawn as fixed references at 100% and 0%. Adaptive
        V1 [PROJECT] selects one parent mechanism globally from alpha and so
        steps between the two references; Adaptive V2 [PROJECT -
        EXPERIMENTAL] decides per blocked request from the runtime state and
        therefore produces intermediate ratios, meaning SPIN and SUSPEND
        decisions coexist within a single run. Adaptive V2 has no published
        blocking theorem; these are empirical observed results only.
        """)
    return table


# =====================================================================
# Appendix figure - critical-section sensitivity (the known limitation)
# =====================================================================

def figure_appendix(records):
    rows = pick(records, sweep="csp")

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    table = []

    for protocol in PROTOCOLS:
        triples = [
            schedulability(pick(rows, csp=c, protocol=protocol))
            for c in SWEEP_CSP
        ]
        sync_curve(ax, SWEEP_CSP, [p for p, _, _ in triples], protocol,
                   yerr=bars(triples))
        for csp, (p, lo, hi) in zip(SWEEP_CSP, triples):
            table.append(dict(csp=csp, protocol=LABEL[protocol],
                              schedulability_pct=round(p, 2),
                              ci_low=round(lo, 2), ci_high=round(hi, 2)))

    pct_axis(ax, "Observed schedulability")
    ax.set_xlabel("Critical-section proportion  CSP")
    ax.set_xticks(SWEEP_CSP)
    ax.legend(loc="upper right")

    fig.tight_layout()
    save(fig, "figA_critical_section_sensitivity")

    write_csv("figA_critical_section_sensitivity", table,
              ["csp", "protocol", "schedulability_pct", "ci_low", "ci_high"])
    write_json("figA_critical_section_sensitivity", dict(
        baseline="B", fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                                 num_resources=4, alpha=SYNC_ALPHA,
                                 accesses_per_resource=FIXED_REQUESTS),
        swept="csp", values=SWEEP_CSP, task_sets=SETS, seeds="1..100",
        metric="observed schedulability (zero deadline misses)",
        raw="results/final/sync_records.json",
    ))
    write_caption("figA_critical_section_sensitivity", """
        Appendix Figure A. Sensitivity to increasing critical-section demand.
        RESEARCH QUESTION: how do the four synchronization mechanisms respond
        as the share of execution spent inside critical sections grows?
        SWEPT: CSP, the fraction of each vertex's execution performed inside
        a critical section. FIXED: 16 processors, 4 heavy DAG tasks,
        U_norm = 0.5, 4 shared resources, 80 requests per resource,
        alpha = 1. 100 task sets per point, seeds 1-100; identical workloads
        across protocols. METRIC: observed schedulability, the fraction of
        task sets with zero deadline misses; error bars are 95% Wilson score
        intervals. This figure documents the operating limitation of Adaptive
        V2: suspension overhead is charged inside lock-held execution, so
        each suspension lengthens the critical section that every request
        queued behind the holder must wait through. As CSP grows, that
        propagation dominates and V2's suspension decisions become expensive,
        so its advantage over fixed spinning disappears. Adaptive V2 is not
        claimed to be universally superior.
        """)
    return table


def figures():
    print("Drawing final thesis figures ...")
    records = load()
    out = {}
    out["fig1"] = figure1()
    out["fig2"] = figure2()
    out["fig3"] = figure3(records)
    out["fig4"] = figure4(records)
    out["figA"] = figure_appendix(records)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode == "smoke":
        collect(list(range(1, 4)), tag="smoke_records")
    elif mode in ("collect", "all"):
        collect(SEEDS)
        if mode == "all":
            figures()
    elif mode == "figures":
        figures()
