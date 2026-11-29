"""Appendix / debug figures: S4, S7, S8, G1 (+ a note on G2/G3)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import thesis_figures as tf
from thesis_figures import bars, wilson
from eval_figures import pct_axis
from eval_figures import LABEL, PROTOCOLS, STYLE, line, save

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "eval"
FIG = HERE / "figures" / "eval"
ALPHA_COLOUR = {0.5: "#1b7f4b", 1.0: "#1f4e9c", 3.0: "#c1440e"}


def sched(rows):
    return wilson(sum(r["schedulable"] for r in rows), len(rows)) if rows \
        else (float("nan"), 0.0, 100.0)


# ---------------------------------------------------------------- S7
def s7():
    runs = json.load(open(RES / "decisions.json"))
    edges = [0, 1, 2, 3, 4, 6, 8, 12, 20, 100]

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    summary = []

    for alpha in (0.5, 1.0, 3.0):
        decisions = [d for r in runs if r["alpha"] == alpha
                     for d in r["decision_log"]]
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            binned = [d for d in decisions if lo <= d["depth"] < hi]
            if len(binned) < 50:
                continue
            spin = sum(1 for d in binned if d["mode"] == "spin")
            xs.append(lo if hi - lo == 1 else (lo + min(hi, 20)) / 2)
            ys.append(100.0 * spin / len(binned))
            summary.append(dict(alpha=alpha, depth_low=lo, depth_high=hi,
                                decisions=len(binned),
                                spin_pct=round(100.0 * spin / len(binned), 2)))
        ax.plot(xs, ys, marker="o", markerfacecolor="white",
                markeredgewidth=0.8, color=ALPHA_COLOUR[alpha],
                label=rf"$\alpha = {alpha:g}$")

    pct_axis(ax, "Requests choosing SPIN")
    ax.set_xlabel("Queue depth observed at the decision")
    ax.legend(loc="upper right", title="Suspension overhead", fontsize=7.6,
              title_fontsize=7.6)
    fig.tight_layout()
    save(fig, "S7_depth_vs_decision",
         dict(source="results/eval/decisions.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, csp=0.10, accesses_per_resource=80),
              swept="queue depth OBSERVED at runtime (not a configured "
                    "parameter)", seeds="1..20", protocol="Adaptive V2",
              decisions=sum(len(r["decision_log"]) for r in runs),
              metric="share of blocked requests choosing SPIN"),
         """S7. Does Adaptive V2 react to runtime contention? QUESTION: does
         the queue state a request actually observes change what it decides?
         X-AXIS: queue depth at the moment of decision - an OBSERVED runtime
         quantity, not a configured sweep; the workload is held fixed and the
         recorded decisions are grouped by the depth each request saw. FIXED
         (Baseline B): 16 processors, 4 heavy DAG tasks, U_norm = 0.5, 4
         resources, 80 requests per resource, CSP = 0.10; seeds 1-20, one
         curve per alpha. METRIC: share of blocked requests choosing SPIN.
         This validates the claimed mechanism directly: the same protocol at
         the same alpha resolves differently depending on the contention the
         request meets.""")
    json.dump(summary, open(RES / "S7_depth_vs_decision.json", "w"), indent=2)


# ---------------------------------------------------------------- S8
def s8():
    rows = json.load(open(RES / "s8_contention_alpha.json"))
    final = json.load(open(HERE / "results" / "final" / "sync_records.json"))
    requests = sorted({r["accesses_per_resource"] for r in rows})

    def spin(req, alpha):
        if alpha == 1.0:
            sub = [r for r in final if r["sweep"] == "requests"
                   and r["requests"] == req and r["protocol"] == "v2"]
        else:
            sub = [r for r in rows if r["accesses_per_resource"] == req
                   and r["alpha"] == alpha and r["protocol"] == "v2"]
        total = sum(r["decisions"] for r in sub)
        return 100.0 * sum(r["spins"] for r in sub) / total if total else float("nan")

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for alpha in (0.5, 1.0, 3.0):
        ax.plot(requests, [spin(r, alpha) for r in requests], marker="o",
                markerfacecolor="white", markeredgewidth=0.8,
                color=ALPHA_COLOUR[alpha], label=rf"$\alpha = {alpha:g}$")
    pct_axis(ax, "Blocked requests choosing SPIN")
    ax.set_xscale("log"); ax.set_xticks(requests)
    ax.set_xticklabels([str(v) for v in requests]); ax.minorticks_off()
    ax.set_xlabel("Requests per resource")
    ax.legend(loc="upper right", title="Suspension overhead", fontsize=7.6,
              title_fontsize=7.6)
    fig.tight_layout()
    save(fig, "S8_contention_vs_spin",
         dict(source=["results/eval/s8_contention_alpha.json",
                      "results/final/sync_records.json (alpha=1.0)"],
              baseline="B", swept="accesses_per_resource", series="alpha",
              values=requests, task_sets=100, seeds="1..100",
              protocol="Adaptive V2",
              metric="policy spin ratio (%)"),
         """S8. Contention versus adaptive decisions. QUESTION: does Adaptive
         V2 change its behaviour as workload contention changes, at a fixed
         suspension overhead? SWEPT: requests per resource, with one curve per
         alpha. FIXED (Baseline B): 16 processors, 4 heavy DAG tasks,
         U_norm = 0.5, 4 resources, CSP = 0.10. 100 task sets per point, seeds
         1-100. METRIC: policy spin ratio. Adaptive V1 is not drawn because it
         reads only alpha and is therefore constant along this axis by
         construction. The downward slope is the point: at fixed alpha, more
         contention makes V2 suspend more often, because the estimated wait it
         would burn by spinning grows with the queue.""")


# ---------------------------------------------------------------- G1
def g1():
    rows = json.load(open(RES / "g1_resources.json"))
    values = sorted({r["num_resources"] for r in rows})

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for p in PROTOCOLS:
        w = [sched([r for r in rows if r["num_resources"] == v
                    and r["protocol"] == p]) for v in values]
        line(ax, values, [q for q, _, _ in w], p, yerr=bars(w))
    pct_axis(ax, "Observed schedulability")
    ax.set_ylim(58, 103)
    ax.set_xlabel("Number of shared resources  $n_r$")
    ax.set_xticks(values)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "G1_resource_count",
         dict(source="results/eval/g1_resources.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5, csp=0.10,
                         alpha=1.0, accesses_per_resource=80),
              swept="num_resources", values=values, task_sets=100,
              seeds="1..100",
              metric="observed schedulability (zero deadline misses)",
              note="y-axis starts at 60% because every protocol stays above "
                   "that; the full range hides the only discriminating point"),
         """G1. Sensitivity to the number of shared resources. QUESTION: do
         the protocol conclusions depend on the particular resource count used
         throughout the study? SWEPT: n_r. FIXED (Baseline B): 16 processors,
         4 heavy DAG tasks, U_norm = 0.5, 80 requests per resource,
         CSP = 0.10, alpha = 1. 100 task sets per point, seeds 1-100. METRIC:
         observed schedulability; 95% Wilson intervals. The y-axis is clipped
         at 60% because no protocol falls below it. Contention concentrates as
         n_r falls - with the same total number of requests spread over fewer
         locks, each lock is busier - so only n_r = 2 separates the protocols.
         From n_r = 4 upward every protocol is saturated, which is why the
         rest of the study fixes n_r = 4 without loss.""")


if __name__ == "__main__":
    print("Appendix figures ...")
    s7(); s8(); g1()


# ---------------------------------------------------------------- S1b
def s1b():
    rows = json.load(open(RES / "s1b_contention_csp020.json"))
    values = sorted({r["accesses_per_resource"] for r in rows})

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for p in PROTOCOLS:
        w = [sched([r for r in rows if r["accesses_per_resource"] == v
                    and r["protocol"] == p]) for v in values]
        line(ax, values, [q for q, _, _ in w], p, yerr=bars(w))
    pct_axis(ax, "Observed schedulability")
    ax.set_ylim(-4, 104)
    ax.set_xscale("log"); ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values]); ax.minorticks_off()
    ax.set_xlabel("Requests per resource")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "S1b_contention_csp020",
         dict(source="results/eval/s1b_contention_csp020.json", baseline="B",
              fixed=dict(num_cores=16, num_tasks=4, u_norm=0.5,
                         num_resources=4, csp=0.20, alpha=1.0,
                         edge_servers=0),
              swept="accesses_per_resource", values=values, task_sets=100,
              seeds="1..100",
              metric="observed schedulability (zero deadline misses)",
              note="companion to S1, which uses CSP = 0.10 and saturates "
                   "above 95% for every protocol"),
         """S1b. Synchronization protocols under increasing contention, at the
         stressed operating point. QUESTION: how do fixed and adaptive
         synchronization mechanisms respond as contention increases, in a
         regime where contention actually loads the system? SWEPT: requests
         per resource. FIXED (Baseline B): 16 processors, 4 heavy DAG tasks,
         U_norm = 0.5, 4 resources, CSP = 0.20, alpha = 1.0, no edge. 100 task
         sets per point, seeds 1-100; all protocols receive the identical task
         set, resource decomposition and lock-free allocation plan. METRIC:
         observed schedulability; 95% Wilson intervals. This figure exists
         because its CSP = 0.10 companion (S1) saturates: there every protocol
         stays above 95% and the sweep cannot discriminate. At CSP = 0.20 the
         mechanisms separate sharply: LPP suspension collapses from 100% to 1%
         as the queues lengthen, while FIFO spinning degrades gracefully.
         Adaptive V1 coincides exactly with FIFO because alpha = 1.0 exceeds
         its 0.8 threshold, which is its defining behaviour rather than an
         anomaly. Adaptive V2 [PROJECT - EXPERIMENTAL] stays at or above FIFO
         at every point, most visibly at 50 requests per resource (92% against
         80%), and its spin ratio falls from 42.8% to 27.0% across the sweep,
         so the gain comes with a measurable shift in its decisions rather
         than from becoming a fixed protocol.""")
