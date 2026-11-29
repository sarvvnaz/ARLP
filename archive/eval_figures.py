"""
Group A evaluation figures (main set).  Plotting only.

Data sources, recorded per figure in results/eval/<name>_config.json:
  A1  results/fig1_federated_load.csv        (validated, 100 task sets)
  A2  results/fig5_edge_offloading.csv       (validated, 100 task sets)
  A3  results/fig6_edge_speed.csv            (validated, 100 task sets)
  S1..S6  results/final/sync_records.json    (5600 raw runs, 100 task sets)
"""
from __future__ import annotations

import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import thesis_figures as tf
from thesis_figures import bars, curve, pct_axis as _pct_axis, wilson


def pct_axis(ax, label):
    """Percent axis with padding so curves sitting at 0% or 100% stay visible."""
    _pct_axis(ax, label)
    ax.set_ylim(-4, 104)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "eval"
RES = HERE / "results" / "eval"
FINAL = HERE / "results" / "final"

PROTOCOLS = ["fifo", "lpp", "v1", "v2"]
LABEL = {"fifo": "FIFO", "lpp": "LPP",
         "v1": "Adaptive V1", "v2": "Adaptive V2"}
STYLE = {
    "fifo": dict(color="#1f4e9c", marker="o", linestyle="-"),
    "lpp":  dict(color="#c1440e", marker="s", linestyle="--"),
    "v1":   dict(color="#1b7f4b", marker="^", linestyle="-."),
    "v2":   dict(color="#6a3d9a", marker="D", linestyle="-"),
}
ALPHAS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
REQUESTS = [10, 30, 50, 80, 150]
CSPS = [0.10, 0.20, 0.30]


def line(ax, xs, ys, protocol, yerr=None, label=None):
    st = STYLE[protocol]
    if yerr is not None:
        ax.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor=st["color"],
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.55, zorder=2)
    ax.plot(xs, ys, label=label or LABEL[protocol], markeredgewidth=0.8,
            markerfacecolor="white", zorder=3, **st)


def save(fig, name, meta, caption):
    FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    json.dump(meta, open(RES / f"{name}_config.json", "w"), indent=2)
    open(FIG / f"{name}_caption.txt", "w").write(" ".join(caption.split()) + "\n")
    print(f"    {name}.png/.pdf")


def sync_rows():
    return json.load(open(FINAL / "sync_records.json"))


def pick(rows, **crit):
    out = rows
    for k, v in crit.items():
        out = [r for r in out if r[k] == v]
    return out


def sched(rows):
    return wilson(sum(r["schedulable"] for r in rows), len(rows)) if rows \
        else (float("nan"), 0.0, 100.0)


def spin_pct(rows, effective=False):
    total = sum(r["decisions"] for r in rows)
    if not total:
        return float("nan")
    hit = sum(r["spins"] - (r["demoted"] if effective else 0) for r in rows)
    return 100.0 * hit / total


# ---------------------------------------------------------------- A1
def a1():
    rows = list(csv.DictReader(open(HERE / "results" / "fig1_federated_load.csv")))
    xs = [float(r["u_norm"]) for r in rows]
    w = [wilson(int(r["alloc_ok"]), int(r["generated"])) for r in rows]

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    curve(ax, xs, [p for p, _, _ in w], "alloc", "Allocation feasibility",
          yerr=bars(w))
    pct_axis(ax, "Task sets with a feasible placement")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    fig.tight_layout()
    save(fig, "A1_federated_load",
         dict(source="results/fig1_federated_load.csv", baseline="A",
              fixed=dict(num_cores=16, num_tasks=4, heavy_only=True, csp=0.1,
                         edge_servers=0, locking="none"),
              swept="u_norm", task_sets=100, seeds="1..100",
              metric="allocation feasibility (%)"),
         """A1. Federated allocation as computational demand grows. QUESTION:
         does the federated allocator behave correctly as demand approaches
         platform capacity? SWEPT: U_norm. FIXED (Baseline A): 16 processors,
         4 heavy DAG tasks, CSP = 0.1, no edge, no locking. 100 task sets per
         point, seeds 1-100. METRIC: allocation feasibility; 95% Wilson
         intervals. VALIDATION NOTE: the simulator is run only on task sets
         that were successfully allocated, and every one of them met all
         deadlines, so the allocation test is not optimistic on this
         workload.""")
    return rows


# ---------------------------------------------------------------- A2
def a2():
    rows = list(csv.DictReader(open(HERE / "results" / "fig5_edge_offloading.csv")))
    xs = [float(r["u_norm"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    for arm, lab in (("local", "Local only"), ("edge", "Local + Edge")):
        w = [wilson(int(r[f"{arm}_alloc_ok"]), int(r[f"{arm}_generated"]))
             for r in rows]
        curve(ax, xs, [p for p, _, _ in w], arm, lab, yerr=bars(w))
    pct_axis(ax, "Task sets with a feasible placement")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.legend(loc="lower left"); ax.set_title("(a) Allocation feasibility", fontsize=9)

    ax = axes[1]
    ax.plot(xs, [float(r["pct_offloaded"]) for r in rows], color="#c1440e",
            marker="s", markerfacecolor="white", markeredgewidth=0.8)
    pct_axis(ax, "Tasks placed on an edge server")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_title("(b) Offloaded share", fontsize=9)
    fig.tight_layout()
    save(fig, "A2_edge_offloading",
         dict(source="results/fig5_edge_offloading.csv", baseline="C",
              fixed=dict(local_cores=8, num_tasks=4, edge_servers=2,
                         cores_per_edge_server=8, edge_speed=2.0,
                         offload_factor=0.25, csp=0.1),
              swept="u_norm", task_sets=100, seeds="1..100",
              metric="allocation feasibility (%)",
              note="the simulator does not model transfer delay, so runtime "
                   "R/D and runtime schedulability are not reported here"),
         """A2. Whole-task edge offloading. QUESTION: does whole-task edge
         execution expand the range of workloads for which a feasible
         placement exists? SWEPT: U_norm. FIXED (Baseline C): 8 local
         processors, 4 tasks, 2 edge servers of 8 processors, edge speed 2.0,
         offload factor 0.25, CSP = 0.1; both arms receive the identical
         workload per seed. 100 task sets per point, seeds 1-100. METRIC:
         allocation feasibility, NOT observed schedulability: the runtime does
         not model network transfer delay, so only the placement claim is
         supported. Node-level migration is not evaluated.""")
    return rows


# ---------------------------------------------------------------- A3
def a3():
    rows = list(csv.DictReader(open(HERE / "results" / "fig6_edge_speed.csv")))
    key = "edge_speed" if "edge_speed" in rows[0] else list(rows[0])[0]
    xs = [float(r[key]) for r in rows]
    col = "edge_alloc_ok" if "edge_alloc_ok" in rows[0] else "alloc_ok"
    gen = "edge_generated" if "edge_generated" in rows[0] else "generated"
    w = [wilson(int(r[col]), int(r[gen])) for r in rows]

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    curve(ax, xs, [p for p, _, _ in w], "edge", "Local + Edge", yerr=bars(w))
    pct_axis(ax, "Task sets with a feasible placement")
    ax.set_xlabel("Edge execution speed  (x local speed)")
    fig.tight_layout()
    save(fig, "A3_edge_speed",
         dict(source="results/fig6_edge_speed.csv", baseline="C",
              fixed=dict(u_norm=0.8, local_cores=8, edge_servers=2,
                         cores_per_edge_server=8, csp=0.1),
              swept="edge_speed", task_sets=100, seeds="1..100",
              metric="allocation feasibility (%)"),
         """A3. Edge capacity sensitivity. QUESTION: how strongly does edge
         execution speed influence placement feasibility? SWEPT: edge
         execution speed. FIXED (Baseline C): U_norm = 0.8, 8 local
         processors, 2 edge servers of 8 processors, CSP = 0.1. 100 task sets
         per point, seeds 1-100. METRIC: allocation feasibility; 95% Wilson
         intervals.""")
    return rows


# ---------------------------------------------------------------- S1
def s1(records):
    rows = pick(records, sweep="requests")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for p in PROTOCOLS:
        w = [sched(pick(rows, requests=r, protocol=p)) for r in REQUESTS]
        line(ax, REQUESTS, [q for q, _, _ in w], p, yerr=bars(w))
    pct_axis(ax, "Observed schedulability")
    ax.set_xlabel("Requests per resource")
    ax.set_xscale("log"); ax.set_xticks(REQUESTS)
    ax.set_xticklabels([str(v) for v in REQUESTS]); ax.minorticks_off()
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "S1_contention",
         dict(source="results/final/sync_records.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, csp=0.10, alpha=1.0, edge_servers=0),
              swept="accesses_per_resource", values=REQUESTS,
              task_sets=100, seeds="1..100",
              metric="observed schedulability (zero deadline misses)"),
         """S1. Synchronization protocols under increasing contention.
         QUESTION: how do fixed and adaptive synchronization mechanisms
         respond as shared-resource contention increases? SWEPT: requests per
         resource. FIXED (Baseline B): 16 processors, 4 heavy DAG tasks,
         U_norm = 0.5, 4 resources, CSP = 0.10, alpha = 1.0, no edge. 100 task
         sets per point, seeds 1-100; all protocols receive the identical task
         set, resource decomposition and lock-free allocation plan. METRIC:
         observed schedulability, the fraction of task sets with zero deadline
         misses; 95% Wilson intervals. Adaptive V1 coincides with one parent
         by construction (alpha = 1.0 > 0.8, so it selects FIFO spinning).""")


# ---------------------------------------------------------------- S2
def s2(records):
    rows = pick(records, sweep="alpha")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for p in PROTOCOLS:
        w = [sched(pick(rows, alpha=a, protocol=p)) for a in ALPHAS]
        line(ax, ALPHAS, [q for q, _, _ in w], p, yerr=bars(w))
    pct_axis(ax, "Observed schedulability")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(ALPHAS); ax.set_xlim(-0.25, 5.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "S2_alpha_schedulability",
         dict(source="results/final/sync_records.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, csp=0.10,
                         accesses_per_resource=80, edge_servers=0),
              swept="alpha", values=ALPHAS, task_sets=100, seeds="1..100",
              metric="observed schedulability (zero deadline misses)",
              note="FIFO never suspends and is alpha-invariant; it is "
                   "simulated once per workload and replicated across alpha"),
         """S2. Sensitivity to suspension overhead. QUESTION: how does
         increasing suspension cost change protocol behaviour? SWEPT: alpha,
         the dimensionless suspension-overhead ratio in which one suspension
         inflates a critical section from L to (1+alpha)L. FIXED (Baseline B):
         16 processors, 4 heavy DAG tasks, U_norm = 0.5, 4 resources, 80
         requests per resource, CSP = 0.10. 100 task sets per point, seeds
         1-100, identical workloads across protocols. METRIC: observed
         schedulability; 95% Wilson intervals. FIFO does not suspend and is
         therefore flat in alpha; Adaptive V1 steps from LPP to FIFO at its
         alpha = 0.8 threshold.""")


# ---------------------------------------------------------------- S3
def s3(records):
    rows = pick(records, sweep="alpha")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.axhline(100, color=STYLE["fifo"]["color"], linewidth=1.2, linestyle=":",
               zorder=1, label="FIFO reference (always spins)")
    ax.axhline(0, color=STYLE["lpp"]["color"], linewidth=1.2, linestyle=":",
               zorder=1, label="LPP reference (always suspends)")
    for p in ("v1", "v2"):
        line(ax, ALPHAS, [spin_pct(pick(rows, alpha=a, protocol=p))
                          for a in ALPHAS], p)
    pct_axis(ax, "Blocked requests choosing SPIN")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(ALPHAS); ax.set_xlim(-0.25, 5.25)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in ("FIFO reference (always spins)",
                                  LABEL["v2"], LABEL["v1"],
                                  "LPP reference (always suspends)")]
    ax.legend([h[i] for i in order], [l[i] for i in order],
              loc="center right", fontsize=7.6)
    fig.tight_layout()
    save(fig, "S3_adaptive_decisions",
         dict(source="results/final/sync_records.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, csp=0.10, accesses_per_resource=80),
              swept="alpha", values=ALPHAS, task_sets=100, seeds="1..100",
              metric="policy spin ratio (% of blocked requests choosing SPIN)"),
         """S3. Adaptive decision behaviour. QUESTION: does Adaptive V2
         actually perform runtime adaptation, and how does it differ from
         Adaptive V1's global selection? SWEPT: alpha. FIXED (Baseline B): 16
         processors, 4 heavy DAG tasks, U_norm = 0.5, 4 resources, 80 requests
         per resource, CSP = 0.10. 100 task sets per point, seeds 1-100.
         METRIC: policy spin ratio, the percentage of blocked requests that
         chose to spin; FIFO and LPP are fixed references at 100% and 0%.
         Adaptive V1 [PROJECT] selects one parent globally from alpha and so
         steps between the references, while Adaptive V2 [PROJECT -
         EXPERIMENTAL] decides per blocked request and produces intermediate
         ratios, meaning SPIN and SUSPEND decisions coexist inside one run.
         Schedulability alone cannot demonstrate this, which is why this
         figure exists.""")


# ---------------------------------------------------------------- S5
def s5(records):
    rows = pick(records, sweep="alpha")
    policy = [spin_pct(pick(rows, alpha=a, protocol="v2")) for a in ALPHAS]
    effective = [spin_pct(pick(rows, alpha=a, protocol="v2"), True)
                 for a in ALPHAS]

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    line(ax, ALPHAS, policy, "v2", label="Policy decision (chose SPIN)")
    ax.plot(ALPHAS, effective, color=STYLE["v2"]["color"], marker="v",
            linestyle=":", markerfacecolor="white", markeredgewidth=0.8,
            label="Effective (still spinning after demotion)")
    ax.fill_between(ALPHAS, effective, policy, color=STYLE["v2"]["color"],
                    alpha=0.13, label="Converted by forced demotion")
    pct_axis(ax, "Blocked requests spinning")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(ALPHAS); ax.set_xlim(-0.25, 5.25)
    ax.legend(loc="upper left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "S5_policy_vs_effective",
         dict(source="results/final/sync_records.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, csp=0.10, accesses_per_resource=80),
              swept="alpha", values=ALPHAS, task_sets=100, seeds="1..100",
              metric="policy vs effective spin ratio (%)"),
         """S5. Policy decision versus effective runtime behaviour. QUESTION:
         does what the protocol actually does at runtime differ from what the
         policy decided? SWEPT: alpha. FIXED (Baseline B): 16 processors, 4
         heavy DAG tasks, U_norm = 0.5, 4 resources, 80 requests per resource,
         CSP = 0.10. 100 task sets per point, seeds 1-100. METRIC: policy spin
         ratio, the share of blocked requests that chose SPIN, against
         effective spin ratio, the share still spinning after forced
         demotions. A forced demotion is a correctness mechanism, not a
         policy decision: a granted lock holder must not stall behind a
         non-preemptible spinner, so the spinner yields its processor while
         keeping its FIFO position. The shaded band is the gap between
         intention and outcome.""")


# ---------------------------------------------------------------- S6
def s6(records):
    rows = pick(records, sweep="csp")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for p in PROTOCOLS:
        w = [sched(pick(rows, csp=c, protocol=p)) for c in CSPS]
        line(ax, CSPS, [q for q, _, _ in w], p, yerr=bars(w))
    pct_axis(ax, "Observed schedulability")
    ax.set_xlabel("Critical-section proportion  CSP")
    ax.set_xticks(CSPS)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "S6_critical_section",
         dict(source="results/final/sync_records.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, alpha=1.0,
                         accesses_per_resource=80),
              swept="csp", values=CSPS, task_sets=100, seeds="1..100",
              metric="observed schedulability (zero deadline misses)"),
         """S6. Critical-section sensitivity, a limitation analysis.
         QUESTION: where does Adaptive V2 stop being effective? SWEPT: CSP,
         the fraction of each vertex's execution spent inside critical
         sections. FIXED (Baseline B): 16 processors, 4 heavy DAG tasks,
         U_norm = 0.5, 4 resources, 80 requests per resource, alpha = 1. 100
         task sets per point, seeds 1-100, identical workloads across
         protocols. METRIC: observed schedulability; 95% Wilson intervals.
         Suspension overhead is charged inside lock-held execution, so each
         suspension lengthens the critical section that every request queued
         behind the holder must wait through. As CSP grows this propagation
         dominates and V2's advantage disappears. Negative result, reported
         deliberately: Adaptive V2 is not universally superior.""")


def main():
    print("Group A main figures ...")
    a1(); a2(); a3()
    records = sync_rows()
    s1(records); s2(records); s3(records); s5(records); s6(records)


if __name__ == "__main__":
    main()
