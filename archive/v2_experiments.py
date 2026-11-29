"""
[PROJECT - EXPERIMENTAL] Adaptive V2 - Contention-Aware Hybrid Lock.
Validation experiments and thesis-quality figures.

RESEARCH QUESTION
    Does Adaptive V2 demonstrate meaningful runtime adaptation, and under
    what workload conditions does that adaptation help or hurt?

The protocol implementation is FROZEN. This script only measures it. It
never imports or writes thesis_figures.py, final_charts.py or
platform_charts.py, and it writes only to figures/v2/ and results/v2/.

PROTOCOLS
    FIFO          fixed spinning policy
    LPP           fixed suspension policy
    Adaptive V1   configuration-time protocol selector
    Adaptive V2   runtime per-request adaptive protocol

TWO SPIN METRICS, NEVER COMBINED
    policy spin ratio     share of blocked requests that CHOSE to spin
    effective spin ratio  share that actually remained spinning, i.e. the
                          policy's spinners minus those a forced demotion
                          later converted into suspenders

    Forced demotion is a correctness mechanism (a granted lock holder must
    not stall behind a non-preemptible spinner), not a policy decision, so
    it is reported apart from the decision counts throughout.

USAGE
    python v2_experiments.py collect      run the grid, write results/v2/
    python v2_experiments.py figures      draw figures/v2/ from the records
    python v2_experiments.py all          both
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from allocation import allocate_taskset
from config import Config
from generation import generate_taskset
from simulation import Simulator


HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures" / "v2"
RESULTS = HERE / "results" / "v2"
RECORDS = RESULTS / "records.json"


# =====================================================================
# Experiment grid
# =====================================================================

NUM_TASKSETS = 100
ALPHAS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
CONTENTIONS = [40, 80, 160]        # accesses per resource
CSPS = [0.1, 0.2, 0.3]             # critical-section share of task work

# The slice each single-axis figure is drawn from.
BASE_CSP = 0.1
BASE_CONTENTION = 80

# [PROJECT] V1's paper-informed threshold, drawn on Figure A1 for context.
V1_THRESHOLD = 0.8

PROTOCOL_LABEL = {
    "fifo": "FIFO",
    "lpp": "LPP",
    "v1": "Adaptive V1",
    "v2": "Adaptive V2",
}


def build_case(seed: int, contention: int, csp: float):
    """One task set plus its allocation plan. Identical for every protocol."""

    cfg = Config(
        seed=seed,
        num_cores=16,
        u_norm=0.5,
        num_tasks=4,
        num_edge_servers=0,
        heavy_only=True,
        heavy_u_max=3.0,
        heavy_theta_range=(0.25, 0.6),
        heavy_core_limit=16,
        generation_attempts=800,
        csp=csp,
        num_resources=2,
        accesses_per_resource=contention,
    )
    taskset = generate_taskset(cfg)
    plan = allocate_taskset(taskset)
    return taskset, plan


def usable(taskset, plan) -> bool:
    if not getattr(plan, "feasible", True):
        return False
    return all(task.id in plan.placements for task in taskset.tasks)


# =====================================================================
# One measured run
# =====================================================================

@dataclass
class Record:
    """Everything one simulation contributes to the evaluation."""

    seed: int
    csp: float
    contention: int
    alpha: float
    protocol: str

    schedulable: bool
    miss_ratio: float
    response_ratio_mean: float
    response_ratio_max: float

    spin_time: float
    suspend_time: float
    suspension_overhead: float
    suspension_events: int          # per task set: how many episodes ran

    # Adaptive only; 0 / nan for FIFO and LPP.
    decisions: int = 0
    spins: int = 0
    suspends: int = 0
    demoted: int = 0                # decisions whose spinner was demoted
    forced_demotions: int = 0
    queue_depth_mean: float = float("nan")
    estimated_wait_mean: float = float("nan")
    spin_cost_mean: float = float("nan")
    suspend_cost_mean: float = float("nan")

    @property
    def policy_spin_ratio(self) -> float:
        return self.spins / self.decisions if self.decisions else float("nan")

    @property
    def effective_spin_ratio(self) -> float:
        """Spinners that were never demoted, over all decisions."""
        if not self.decisions:
            return float("nan")
        return (self.spins - self.demoted) / self.decisions

    @property
    def effective_suspend_ratio(self) -> float:
        if not self.decisions:
            return float("nan")
        return (self.suspends + self.demoted) / self.decisions


def measure(taskset, plan, protocol: str, alpha: float) -> Record:
    kind = "adaptive" if protocol in ("v1", "v2") else protocol
    version = "v2-cahl" if protocol == "v2" else "v1"

    sim = Simulator(
        taskset,
        horizon=taskset.hyperperiod,
        protocol=kind,
        plan=plan,
        suspension_alpha=alpha,
        adaptive_policy_version=version,
    )
    result = sim.run()

    ratios = []
    for job in result.jobs:
        relative = job.absolute_deadline - job.release_time
        if job.response_time is not None and relative > 0:
            ratios.append(job.response_time / relative)

    misses = sum(1 for job in result.jobs if job.deadline_missed)

    record = Record(
        seed=0, csp=0.0, contention=0, alpha=alpha, protocol=protocol,
        schedulable=(misses == 0),
        miss_ratio=misses / len(result.jobs) if result.jobs else float("nan"),
        response_ratio_mean=st.mean(ratios) if ratios else float("nan"),
        response_ratio_max=max(ratios) if ratios else float("nan"),
        spin_time=result.spin_time,
        suspend_time=result.suspend_time,
        suspension_overhead=result.suspension_overhead,
        suspension_events=result.suspension_events,
    )

    log = sim.adaptive_log

    if log.total:
        record.decisions = log.total
        record.spins = log.spins
        record.suspends = log.suspends
        record.demoted = log.demoted
        record.forced_demotions = log.forced_demotions
        record.queue_depth_mean = st.mean(d.number_ahead for d in log.decisions)
        record.estimated_wait_mean = st.mean(
            d.estimated_wait for d in log.decisions
        )
        record.spin_cost_mean = st.mean(d.spin_cost for d in log.decisions)
        record.suspend_cost_mean = st.mean(d.suspend_cost for d in log.decisions)

        # Every demotion marks exactly one decision; if this ever fails the
        # effective-spin metric would be wrong, so it is checked, not assumed.
        assert log.demoted == log.forced_demotions, (
            log.demoted, log.forced_demotions
        )

    return record


# =====================================================================
# Collection
# =====================================================================

def collect() -> List[Record]:
    RESULTS.mkdir(parents=True, exist_ok=True)

    records: List[Record] = []
    skipped = 0
    started = time.time()

    total_cases = NUM_TASKSETS * len(CSPS) * len(CONTENTIONS)
    done_cases = 0

    for csp in CSPS:
        for contention in CONTENTIONS:
            for seed in range(1, NUM_TASKSETS + 1):

                taskset, plan = build_case(seed, contention, csp)
                done_cases += 1

                if not usable(taskset, plan):
                    skipped += 1
                    continue

                # FIFO never suspends, so its schedule does not depend on
                # alpha (proved by tests/test_adaptive.py::
                # test_req2_fifo_is_unaffected_by_alpha). Simulated once and
                # replicated across the alpha axis, which saves 5 of every
                # 24 simulations without assuming anything untested.
                fifo = measure(taskset, plan, "fifo", 0.0)

                for alpha in ALPHAS:
                    for protocol in ("fifo", "lpp", "v1", "v2"):
                        if protocol == "fifo":
                            record = Record(**{**asdict(fifo), "alpha": alpha})
                        else:
                            record = measure(taskset, plan, protocol, alpha)

                        record.seed = seed
                        record.csp = csp
                        record.contention = contention
                        records.append(record)

                if done_cases % 25 == 0:
                    rate = (time.time() - started) / done_cases
                    left = (total_cases - done_cases) * rate
                    print(
                        f"  {done_cases:>4}/{total_cases} task sets  "
                        f"({len(records)} runs, {skipped} infeasible)  "
                        f"~{left/60:.1f} min left",
                        flush=True,
                    )

    elapsed = time.time() - started
    print(
        f"\ncollected {len(records)} runs from "
        f"{total_cases - skipped}/{total_cases} usable task sets "
        f"in {elapsed/60:.1f} min"
    )

    with open(RECORDS, "w") as handle:
        json.dump([asdict(r) for r in records], handle)

    write_summary_csv(records)
    return records


def load() -> List[Record]:
    with open(RECORDS) as handle:
        return [Record(**row) for row in json.load(handle)]


# =====================================================================
# Slicing helpers
# =====================================================================

def select(records, **criteria) -> List[Record]:
    out = records
    for key, value in criteria.items():
        out = [r for r in out if getattr(r, key) == value]
    return out


def mean(values) -> float:
    values = [v for v in values if v == v]          # drop NaN
    return st.mean(values) if values else float("nan")


def schedulability(records) -> float:
    """Fraction of task sets with zero deadline misses, in percent."""
    if not records:
        return float("nan")
    return 100.0 * sum(1 for r in records if r.schedulable) / len(records)


def wilson(ok: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), 0.0, 100.0
    p = ok / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p * 100, max(0.0, (c - h) * 100), min(100.0, (c + h) * 100)


def sched_interval(records):
    ok = sum(1 for r in records if r.schedulable)
    return wilson(ok, len(records))


def write_summary_csv(records) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "summary.csv"

    fields = [
        "csp", "contention", "alpha", "protocol", "task_sets",
        "schedulability_pct", "response_ratio_mean", "spin_time",
        "suspend_time", "suspension_overhead", "suspension_events",
        "decisions", "policy_spin_pct", "effective_spin_pct",
        "forced_demotions", "queue_depth_mean",
    ]

    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for csp in CSPS:
            for contention in CONTENTIONS:
                for alpha in ALPHAS:
                    for protocol in ("fifo", "lpp", "v1", "v2"):
                        rows = select(
                            records, csp=csp, contention=contention,
                            alpha=alpha, protocol=protocol,
                        )
                        if not rows:
                            continue
                        writer.writerow({
                            "csp": csp,
                            "contention": contention,
                            "alpha": alpha,
                            "protocol": PROTOCOL_LABEL[protocol],
                            "task_sets": len(rows),
                            "schedulability_pct": f"{schedulability(rows):.2f}",
                            "response_ratio_mean":
                                f"{mean(r.response_ratio_mean for r in rows):.4f}",
                            "spin_time": f"{mean(r.spin_time for r in rows):.2f}",
                            "suspend_time":
                                f"{mean(r.suspend_time for r in rows):.2f}",
                            "suspension_overhead":
                                f"{mean(r.suspension_overhead for r in rows):.2f}",
                            "suspension_events":
                                f"{mean(r.suspension_events for r in rows):.1f}",
                            "decisions": f"{mean(r.decisions for r in rows):.1f}",
                            "policy_spin_pct":
                                f"{100*mean(r.policy_spin_ratio for r in rows):.2f}",
                            "effective_spin_pct":
                                f"{100*mean(r.effective_spin_ratio for r in rows):.2f}",
                            "forced_demotions":
                                f"{mean(r.forced_demotions for r in rows):.1f}",
                            "queue_depth_mean":
                                f"{mean(r.queue_depth_mean for r in rows):.2f}",
                        })

    print(f"  results/v2/summary.csv")




# =====================================================================
# Publication style (copied from the thesis figure style, deliberately
# NOT imported, so this script never loads thesis_figures.py)
# =====================================================================

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.titleweight": "normal",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#cccccc",
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "grid.alpha": 0.5,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
    "lines.markersize": 5.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# Colour + marker + linestyle together, so the figures stay readable when
# printed in grayscale.
STYLE = {
    "fifo":      dict(color="#1f4e9c", marker="o", linestyle="-"),
    "lpp":       dict(color="#c1440e", marker="s", linestyle="--"),
    "v1":        dict(color="#1b7f4b", marker="^", linestyle="-."),
    "v2":        dict(color="#6a3d9a", marker="D", linestyle="-"),
    "policy":    dict(color="#6a3d9a", marker="D", linestyle="-"),
    "effective": dict(color="#b5651d", marker="v", linestyle="--"),
}
INK = "#555555"


def curve(ax, xs, ys, key, label, yerr=None):
    style = STYLE[key]
    if yerr is not None:
        ax.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor=style["color"],
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.55,
                    zorder=2)
    ax.plot(xs, ys, label=label, markeredgewidth=0.8,
            markerfacecolor="white", zorder=3, **style)


def pct_axis(ax, label):
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel(label)


def alpha_axis(ax, label=r"$\alpha$"):
    """Alpha ticks that stay legible in a narrow panel.

    All six swept values are drawn as minor ticks; only the well-separated
    ones are labelled, because 0 and 0.5 collide at panel width.
    """
    ax.set_xticks([0, 1, 2, 3, 5])
    ax.set_xticks(ALPHAS, minor=True)
    ax.set_xlim(-0.3, 5.3)
    ax.set_xlabel(label)


def bars(triples):
    lo, hi = [], []
    for value, low, high in triples:
        v = 0.0 if value != value else value
        lo.append(max(0.0, v - low))
        hi.append(max(0.0, high - v))
    return [lo, hi]


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"    figures/v2/{name}.pdf  figures/v2/{name}.png")


# =====================================================================
# FIGURE A1 - does V2 adapt differently from V1?
# =====================================================================

def figure_a1(records) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))

    for protocol in ("v1", "v2"):
        ys = [
            100 * mean(
                r.policy_spin_ratio
                for r in select(records, csp=BASE_CSP,
                                contention=BASE_CONTENTION,
                                alpha=alpha, protocol=protocol)
            )
            for alpha in ALPHAS
        ]
        curve(ax, ALPHAS, ys, protocol, PROTOCOL_LABEL[protocol])

    # Fixed-policy references as labelled lines, so no text sits on data.
    ax.axhline(100, color=STYLE["fifo"]["color"], linewidth=1.2,
               linestyle=":", zorder=1, label="FIFO reference: always spins")
    ax.axhline(0, color=STYLE["lpp"]["color"], linewidth=1.2,
               linestyle=":", zorder=1, label="LPP reference: always suspends")
    ax.axvline(V1_THRESHOLD, color=INK, linewidth=0.8, linestyle=":", zorder=1)

    ax.annotate(
        "Adaptive V1 threshold\n" + r"$\alpha = 0.8$",
        xy=(V1_THRESHOLD, 62), xytext=(1.30, 72), fontsize=7.5, color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, linewidth=0.7),
    )

    pct_axis(ax, "Blocked requests that chose to spin")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(ALPHAS)
    ax.set_xlim(-0.2, 5.2)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(l) for l in (
        "FIFO reference: always spins",
        PROTOCOL_LABEL["v2"],
        PROTOCOL_LABEL["v1"],
        "LPP reference: always suspends",
    )]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower right", bbox_to_anchor=(0.995, 0.05), fontsize=7.8)
    ax.set_title("Policy spin ratio: what each protocol decided")

    fig.tight_layout()
    save(fig, "fig_a1_alpha_policy_spin")


# =====================================================================
# FIGURE A2 - does the adaptation survive runtime demotion?
# =====================================================================

def figure_a2(records) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))

    slices = [
        select(records, csp=BASE_CSP, contention=BASE_CONTENTION,
               alpha=alpha, protocol="v2")
        for alpha in ALPHAS
    ]

    policy = [100 * mean(r.policy_spin_ratio for r in rows) for rows in slices]
    effective = [
        100 * mean(r.effective_spin_ratio for r in rows) for rows in slices
    ]
    demotions = [mean(r.forced_demotions for r in rows) for rows in slices]

    curve(ax, ALPHAS, policy, "policy",
          "Adaptive V2, policy spin ratio (decisions)")
    curve(ax, ALPHAS, effective, "effective",
          "Adaptive V2, effective spin ratio (after demotion)")

    pct_axis(ax, "Share of blocked requests")
    ax.set_xlabel(r"Suspension-overhead ratio  $\alpha$")
    ax.set_xticks(ALPHAS)
    ax.set_xlim(-0.2, 5.2)

    twin = ax.twinx()
    twin.bar(ALPHAS, demotions, width=0.22, color="#c9c2d8",
             edgecolor="#6a3d9a", linewidth=0.6, zorder=1,
             label="Forced demotions per task set")
    twin.set_ylabel("Forced demotions per task set")
    twin.set_ylim(0, max(1.0, max(demotions) * 3.2))
    twin.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    bar_handle, bar_label = twin.get_legend_handles_labels()
    ax.legend(handles + bar_handle, labels + bar_label,
              loc="upper left", bbox_to_anchor=(0.02, 0.99))
    ax.set_zorder(twin.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_title("Effective spin ratio: what actually happened at run time")

    fig.tight_layout()
    save(fig, "fig_a2_alpha_effective_spin")


# =====================================================================
# FIGURE B - mechanism, not performance: where the frozen equation
# places the SPIN/SUSPEND boundary. No simulation involved.
# =====================================================================

def figure_b() -> None:
    """
    Normalising the frozen rule by the resource mean critical section m:

        SPIN  iff  h_hat + n  <  alpha * c_hat * (1 + n)

    with h_hat = holder_remaining / m, c_hat = cs_length / m and
    n = number_ahead. Both panels draw that boundary exactly.
    """

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    depths = list(range(0, 13))

    # One colour per alpha value, shared by BOTH panels, so a colour never
    # means two different things in the same figure.
    ALPHA_COLOUR = {
        0.25: "#c1440e", 0.5: "#1b7f4b", 0.75: "#6a3d9a",
        1.0: "#1f4e9c", 2.0: "#b5651d", 3.0: "#333333",
    }

    # ---- (a) own critical section equal to the resource mean ----------
    #
    # Boundary: holder_remaining/m = alpha*(1 + n) - n. The holder's
    # remaining work cannot exceed one critical section, so the panel only
    # spans [0, 1]; for alpha >= 1 the boundary leaves that band entirely
    # and the rule spins everywhere, which is stated rather than drawn as
    # four curves overlapping the frame.
    ax = axes[0]
    low_alphas = [0.25, 0.5, 0.75]

    for alpha in low_alphas:
        colour = ALPHA_COLOUR[alpha]
        boundary = [alpha * (1 + n) - n for n in depths]
        ax.plot(depths, boundary, color=colour, linewidth=1.8,
                label=rf"$\alpha = {alpha:g}$")
        ax.fill_between(depths, 0, [max(0.0, b) for b in boundary],
                        color=colour, alpha=0.08, linewidth=0)

    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, 12)
    ax.set_xlabel("Requests already queued ahead")
    ax.set_ylabel("Holder's remaining work\n(fraction of mean critical section)")
    ax.set_title("(a) Request of average length", fontsize=9)
    ax.text(4.6, 0.055, "SPIN below each line", fontsize=7.5, color=INK)
    ax.text(4.6, 0.70, "SUSPEND above it", fontsize=7.5, color=INK)
    ax.text(
        0.35, 0.90,
        r"$\alpha \geq 1$: boundary lies above this panel," "\n"
        "so an average-length request always spins",
        fontsize=7.2, color=INK,
        bbox=dict(fc="white", ec="#cccccc", linewidth=0.6, pad=2.5),
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.74))

    # ---- (b) how the request's own length moves the boundary ----------
    ax = axes[1]
    for alpha in (0.5, 1.0, 2.0, 3.0):
        boundary = [(0.5 + n) / (alpha * (1 + n)) for n in depths]
        ax.plot(depths, boundary, color=ALPHA_COLOUR[alpha], linewidth=1.8,
                label=rf"$\alpha = {alpha:g}$")

    ax.set_ylim(0, 2.2)
    ax.set_xlim(0, 12)
    ax.axhline(1.0, color=INK, linewidth=0.8, linestyle=":")
    ax.text(0.3, 1.06, "own length = resource mean", fontsize=7.2, color=INK)
    ax.set_xlabel("Requests already queued ahead")
    ax.set_ylabel("Own critical section\n(multiples of the resource mean)")
    ax.set_title(
        "(b) Effect of the request's own length\n"
        "(holder half-done through its critical section)", fontsize=9)
    ax.text(5.6, 2.02, "SPIN above each line", fontsize=7.5, color=INK)
    ax.text(5.6, 0.08, "SUSPEND below it", fontsize=7.5, color=INK)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.60), fontsize=7.5)

    fig.suptitle(
        "Decision boundary of the frozen Adaptive V2 rule "
        "(analytical, no simulation)", y=1.005,
    )
    fig.tight_layout()
    save(fig, "fig_b_decision_regions")


# =====================================================================
# FIGURE C - contention sensitivity
# =====================================================================

def figure_c(records) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    shown = [0.5, 1.0, 3.0]
    shades = ["#c1440e", "#6a3d9a", "#1f4e9c"]
    markers = ["s", "D", "o"]

    ax = axes[0]
    for alpha, colour, marker in zip(shown, shades, markers):
        policy, effective = [], []
        for contention in CONTENTIONS:
            rows = select(records, csp=BASE_CSP, contention=contention,
                          alpha=alpha, protocol="v2")
            policy.append(100 * mean(r.policy_spin_ratio for r in rows))
            effective.append(100 * mean(r.effective_spin_ratio for r in rows))

        ax.plot(CONTENTIONS, policy, color=colour, marker=marker,
                linestyle="-", markerfacecolor="white", markeredgewidth=0.8,
                label=rf"$\alpha = {alpha:g}$, policy")
        ax.plot(CONTENTIONS, effective, color=colour, marker=marker,
                linestyle="--", markerfacecolor=colour, markeredgewidth=0.8,
                alpha=0.75, label=rf"$\alpha = {alpha:g}$, effective")

    pct_axis(ax, "Share of blocked requests that spin")
    ax.set_xlabel("Requests per resource")
    ax.set_xticks(CONTENTIONS)
    ax.set_title("(a) Spin ratio vs contention", fontsize=9)
    ax.legend(loc="upper right", ncol=1, fontsize=7)

    ax = axes[1]
    depth = [
        mean(
            r.queue_depth_mean
            for r in select(records, csp=BASE_CSP, contention=contention,
                            alpha=1.0, protocol="v2")
        )
        for contention in CONTENTIONS
    ]
    demotions = [
        mean(
            r.forced_demotions
            for r in select(records, csp=BASE_CSP, contention=contention,
                            alpha=1.0, protocol="v2")
        )
        for contention in CONTENTIONS
    ]

    ax.plot(CONTENTIONS, depth, color="#1f4e9c", marker="o",
            markerfacecolor="white", markeredgewidth=0.8,
            label="Mean queue depth seen at the decision")
    ax.set_ylabel("Requests already queued ahead")
    ax.set_xlabel("Requests per resource")
    ax.set_xticks(CONTENTIONS)
    ax.set_ylim(bottom=0)

    twin = ax.twinx()
    twin.plot(CONTENTIONS, demotions, color="#b5651d", marker="v",
              linestyle="--", markerfacecolor="white", markeredgewidth=0.8,
              label="Forced demotions per task set")
    twin.set_ylabel("Forced demotions per task set")
    twin.set_ylim(bottom=0)
    twin.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    more_handles, more_labels = twin.get_legend_handles_labels()
    ax.legend(handles + more_handles, labels + more_labels,
              loc="upper left", fontsize=7.5)
    ax.set_title(r"(b) What contention changes ($\alpha = 1$)", fontsize=9)

    fig.tight_layout()
    save(fig, "fig_c_contention_spin")


# =====================================================================
# FIGURE D - critical-section sensitivity and the causal chain
# =====================================================================

def figure_d(records) -> None:
    """
    Schedulability against alpha, one panel per critical-section share,
    plus the causal chain that explains the collapse:

        more suspensions -> more alpha*L overhead -> longer lock-held
        time -> deadline misses
    """

    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.4),
                             gridspec_kw=dict(height_ratios=[1.15, 1.0]))

    # ---- top row: schedulability per critical-section share -----------
    for column, csp in enumerate(CSPS):
        ax = axes[0][column]

        for protocol in ("fifo", "lpp", "v1", "v2"):
            values, errors = [], []
            for alpha in ALPHAS:
                rows = select(records, csp=csp, contention=BASE_CONTENTION,
                              alpha=alpha, protocol=protocol)
                values.append(sched_interval(rows))
            ys = [v for v, _, _ in values]
            curve(ax, ALPHAS, ys, protocol, PROTOCOL_LABEL[protocol],
                  yerr=bars(values))

        pct_axis(ax, "Schedulable task sets" if column == 0 else "")
        if column:
            ax.set_yticklabels([])
            ax.set_ylabel("")
        alpha_axis(ax)
        ax.set_title(f"critical-section share = {csp:g}", fontsize=8.5)

    axes[0][0].legend(loc="lower left", fontsize=7.2)

    # ---- bottom row: the causal chain, Adaptive V2 only ---------------
    labels = [f"{csp:g}" for csp in CSPS]
    x = range(len(CSPS))

    def v2_slice(csp, alpha=1.0):
        return select(records, csp=csp, contention=BASE_CONTENTION,
                      alpha=alpha, protocol="v2")

    ax = axes[1][0]
    events = [mean(r.suspension_events for r in v2_slice(csp)) for csp in CSPS]
    ax.bar(x, events, width=0.55, color="#c9c2d8", edgecolor="#6a3d9a",
           linewidth=0.7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Critical-section share")
    ax.set_ylabel("Suspension episodes\nper task set")
    ax.set_title("(1) how many suspensions", fontsize=8.5)

    ax = axes[1][1]
    overhead = [
        mean(r.suspension_overhead for r in v2_slice(csp)) for csp in CSPS
    ]
    ax.bar(x, overhead, width=0.55, color="#f0cdbb", edgecolor="#c1440e",
           linewidth=0.7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Critical-section share")
    ax.set_ylabel(r"Added lock-held time" "\n" r"($\alpha L$ per episode)")
    ax.set_title("(2) how much they cost", fontsize=8.5)

    ax = axes[1][2]
    for protocol in ("fifo", "v2"):
        ys = [
            100 * mean(
                r.miss_ratio
                for r in select(records, csp=csp, contention=BASE_CONTENTION,
                                alpha=1.0, protocol=protocol)
            )
            for csp in CSPS
        ]
        style = STYLE[protocol]
        ax.plot(list(x), ys, label=PROTOCOL_LABEL[protocol],
                markerfacecolor="white", markeredgewidth=0.8, **style)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Critical-section share")
    ax.set_ylabel("Jobs missing their\ndeadline")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_title("(3) what it does to deadlines", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        "Critical-section sensitivity: when adaptation helps, and when "
        "suspension cost dominates\n"
        r"(bottom row: Adaptive V2 at $\alpha = 1$, "
        f"{BASE_CONTENTION} requests per resource)",
        y=1.01, fontsize=9.5,
    )
    fig.tight_layout()
    save(fig, "fig_d_critical_section_sensitivity")


# =====================================================================
# FIGURE E - comparison against the fixed baselines
# =====================================================================

def figure_e(records) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.0))

    # (a) schedulability vs alpha, at the base workload
    ax = axes[0]
    for protocol in ("fifo", "lpp", "v1", "v2"):
        triples = [
            sched_interval(
                select(records, csp=BASE_CSP, contention=BASE_CONTENTION,
                       alpha=alpha, protocol=protocol)
            )
            for alpha in ALPHAS
        ]
        curve(ax, ALPHAS, [v for v, _, _ in triples], protocol,
              PROTOCOL_LABEL[protocol], yerr=bars(triples))
    pct_axis(ax, "Schedulable task sets")
    alpha_axis(ax, r"Suspension-overhead ratio  $\alpha$")
    ax.set_title("(a) vs suspension overhead", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=7.2)

    # (b) schedulability vs contention
    ax = axes[1]
    for protocol in ("fifo", "lpp", "v1", "v2"):
        triples = [
            sched_interval(
                select(records, csp=BASE_CSP, contention=contention,
                       alpha=1.0, protocol=protocol)
            )
            for contention in CONTENTIONS
        ]
        curve(ax, CONTENTIONS, [v for v, _, _ in triples], protocol,
              PROTOCOL_LABEL[protocol], yerr=bars(triples))
    pct_axis(ax, "")
    ax.set_yticklabels([])
    ax.set_xlabel("Requests per resource")
    ax.set_xticks(CONTENTIONS)
    ax.set_title(r"(b) vs contention ($\alpha = 1$)", fontsize=8.5)

    # (c) synchronisation time breakdown
    ax = axes[2]
    protocols = ("fifo", "lpp", "v1", "v2")
    x = range(len(protocols))
    spin = [
        mean(
            r.spin_time
            for r in select(records, csp=BASE_CSP, contention=BASE_CONTENTION,
                            alpha=1.0, protocol=p)
        )
        for p in protocols
    ]
    suspend = [
        mean(
            r.suspend_time
            for r in select(records, csp=BASE_CSP, contention=BASE_CONTENTION,
                            alpha=1.0, protocol=p)
        )
        for p in protocols
    ]
    overhead = [
        mean(
            r.suspension_overhead
            for r in select(records, csp=BASE_CSP, contention=BASE_CONTENTION,
                            alpha=1.0, protocol=p)
        )
        for p in protocols
    ]

    ax.bar(x, spin, width=0.6, label="Spinning (processor held)",
           color="#bcd0ea", edgecolor="#1f4e9c", linewidth=0.7)
    ax.bar(x, suspend, width=0.6, bottom=spin,
           label="Suspended (processor released)",
           color="#f0cdbb", edgecolor="#c1440e", linewidth=0.7)
    ax.bar(x, overhead, width=0.6,
           bottom=[s + w for s, w in zip(spin, suspend)],
           label=r"Suspension overhead ($\alpha L$)",
           color="#d8cfe6", edgecolor="#6a3d9a", linewidth=0.7, hatch="///")
    ax.set_xticks(list(x))
    ax.set_xticklabels([PROTOCOL_LABEL[p] for p in protocols],
                       rotation=20, ha="right")
    ax.set_ylabel("Time per task set")
    tallest = max(s + w + o for s, w, o in zip(spin, suspend, overhead))
    ax.set_ylim(0, tallest * 1.55)          # headroom so no text sits on a bar
    ax.set_title(r"(c) where the waiting time goes ($\alpha = 1$)",
                 fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8, borderpad=0.3,
              labelspacing=0.35, handlelength=1.4)

    fig.suptitle(
        "How Adaptive V2 compares against fixed spinning and fixed "
        "suspension across workload conditions", y=1.02, fontsize=9.5,
    )
    fig.tight_layout()
    save(fig, "fig_e_protocol_comparison")


# =====================================================================
# EXPERIMENT F - individual decisions, manually explainable
# =====================================================================

def decision_examples(count: int = 10) -> str:
    """
    Real logged decisions from one representative run, chosen to span the
    decision space: the widest range of queue depths, with both outcomes
    present. Every row can be checked by hand against the frozen rule.
    """

    taskset, plan = build_case(
        seed=7, contention=BASE_CONTENTION, csp=BASE_CSP
    )
    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol="adaptive",
        plan=plan, suspension_alpha=1.0, adaptive_policy_version="v2-cahl",
    )
    sim.run()

    decisions = sim.adaptive_log.decisions
    spins = [d for d in decisions if d.mode.value == "spin"]
    suspends = [d for d in decisions if d.mode.value == "suspend"]

    def spread(items, k):
        """k items spanning the observed queue-depth range."""
        if not items:
            return []
        ordered = sorted(items, key=lambda d: (d.number_ahead, d.time))
        if len(ordered) <= k:
            return ordered
        step = (len(ordered) - 1) / (k - 1)
        return [ordered[round(i * step)] for i in range(k)]

    chosen = spread(spins, count // 2) + spread(suspends, count - count // 2)
    chosen.sort(key=lambda d: d.time)

    header = (
        "| Resource | alpha | Queue depth | Holder remaining | Mean CS | "
        "Own CS | Estimated wait | Spin cost | Suspend cost | Decision |"
    )
    rule = "|" + "---|" * 10
    lines = [header, rule]

    for d in chosen:
        lines.append(
            f"| R{d.resource_id} | {d.alpha:.1f} | {d.number_ahead} | "
            f"{d.holder_remaining:.2f} | {d.mean_cs_length:.2f} | "
            f"{d.critical_section:.2f} | {d.estimated_wait:.2f} | "
            f"{d.spin_cost:.2f} | {d.suspend_cost:.2f} | "
            f"**{d.mode.value.upper()}** |"
        )

        # Never publish a row the frozen rule does not reproduce.
        assert abs(
            d.estimated_wait
            - (d.holder_remaining + d.number_ahead * d.mean_cs_length)
        ) < 1e-9
        assert abs(
            d.suspend_cost
            - d.alpha * d.critical_section * (1 + d.number_ahead)
        ) < 1e-9
        assert (d.mode.value == "spin") == (d.spin_cost < d.suspend_cost)

    text = "\n".join(lines)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "decision_examples.md", "w") as handle:
        handle.write(
            "# Adaptive V2 - individual decisions\n\n"
            "[PROJECT - EXPERIMENTAL] Real decisions logged during one run "
            f"(seed 7, {BASE_CONTENTION} requests per resource, "
            f"critical-section share {BASE_CSP:g}, alpha = 1.0).\n\n"
            "The frozen rule is\n\n"
            "    estimated_wait = holder_remaining "
            "+ queue_depth * mean_cs_length\n"
            "    spin_cost      = estimated_wait\n"
            "    suspend_cost   = alpha * own_cs * (1 + queue_depth)\n"
            "    SPIN if spin_cost < suspend_cost else SUSPEND\n\n"
            "Every row below reproduces its own decision; the script "
            "asserts this before writing the table.\n\n"
            + text + "\n"
        )

    print(f"  results/v2/decision_examples.md")
    return text


# =====================================================================
# Captions
# =====================================================================

CAPTIONS = {
    "fig_a1_alpha_policy_spin": """**Figure A1. Policy spin ratio against
suspension overhead.** RESEARCH QUESTION: does Adaptive V2 adapt differently
from Adaptive V1, or does it merely reproduce it? WORKLOAD: 100 heavy-only
federated task sets, 16 processors, normalized load 0.5, two shared
resources, 80 requests per resource, critical-section share 0.1; identical
task sets, seeds and allocation plans for every protocol. SWEPT: the
suspension-overhead ratio alpha. WHY IT EXISTS: FIFO always spins and LPP
always suspends, so both are horizontal references. Adaptive V1 is a
configuration-time selector and can only step between those two references
at its threshold alpha = 0.8. Any intermediate value can therefore only be
produced by a protocol that decides per request at run time.""",

    "fig_a2_alpha_effective_spin": """**Figure A2. Effective spin ratio and
forced demotions.** RESEARCH QUESTION: does the adaptation survive the
runtime, or is it undone by the correctness mechanism? WORKLOAD: as Figure
A1. WHY IT EXISTS: a spinner may be forcibly demoted so that a granted lock
holder can obtain a processor, which converts it into a suspender after the
decision was taken. The policy spin ratio counts what the rule chose; the
effective spin ratio counts what actually remained spinning. The two are
reported separately and never combined, and the bars give the number of
forced demotions that separates them. Forced demotion is a correctness
mechanism, not an adaptive decision.""",

    "fig_b_decision_regions": """**Figure B. Decision boundary of the frozen
rule.** RESEARCH QUESTION: why does Adaptive V2 behave the way the measured
figures show? This figure contains no simulation output: it is the frozen
equation itself, normalized by the resource's mean critical section m, so
that SPIN holds exactly when holder_remaining/m + queue_depth is below
alpha * (own_cs/m) * (1 + queue_depth). PANEL (a) fixes the request's own
critical section at the resource mean and shows that for alpha < 1 the spin
region shrinks as the queue deepens, while for alpha > 1 it widens. PANEL
(b) shows the same boundary in terms of the request's own length: a request
longer than the resource mean leans towards spinning, because the
suspension charge it would pay scales with its own critical section. WHY IT
EXISTS: it explains, before any performance figure is interpreted, why
alpha is the dominant input and queue depth only a secondary modifier -
when a request is of average length the critical-section scale cancels from
both sides of the comparison.""",

    "fig_c_contention_spin": """**Figure C. Contention sensitivity.**
RESEARCH QUESTION: does runtime contention influence the decisions at all?
WORKLOAD: as Figure A1, with the number of requests per resource swept over
40, 80 and 160 and critical-section share held at 0.1. PANEL (a) gives the
policy and effective spin ratios for three values of alpha; PANEL (b) gives
the mean queue depth actually observed at the decision point and the number
of forced demotions. WHY IT EXISTS: to establish the SIZE of the contention
effect rather than its existence. Contention shifts the spin ratio, but
alpha selects the level around which it shifts; contention is a secondary
modifier, not the dominant factor.""",

    "fig_d_critical_section_sensitivity": """**Figure D. Critical-section
sensitivity, and the mechanism behind it.** RESEARCH QUESTION: when does
runtime adaptation help, and when does the cost of suspension dominate?
WORKLOAD: as Figure A1, with the critical-section share swept over 0.1, 0.2
and 0.3. TOP ROW: schedulability against alpha for all four protocols, one
panel per critical-section share, with 95% Wilson intervals. BOTTOM ROW:
the causal chain for Adaptive V2 at alpha = 1 - how many suspension
episodes occur, how much lock-held time they add at alpha*L each, and what
that does to deadlines. WHY IT EXISTS: this is the axis on which Adaptive
V2's advantage reverses, and the bottom row shows the mechanism rather than
only the outcome.""",

    "fig_e_protocol_comparison": """**Figure E. Comparison against the fixed
baselines.** RESEARCH QUESTION: how does Adaptive V2 compare against fixed
spinning and fixed suspension across workload conditions? WORKLOAD: 100
task sets per point, identical across protocols. PANEL (a) sweeps alpha,
panel (b) sweeps contention, and panel (c) breaks the waiting time into
spinning, suspension and the alpha*L suspension overhead. WHY IT EXISTS: to
place the runtime hybrid against its two fixed parents and its
configuration-time predecessor under identical conditions. Adaptive V2 may
beat both baselines, lie between them, or fall below either; all four
outcomes are reported as measured.""",
}


def write_captions() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(FIGURES / "captions.md", "w") as handle:
        handle.write("# Adaptive V2 figures - captions\n\n")
        handle.write(
            "[PROJECT - EXPERIMENTAL] Adaptive V2 is a heuristic runtime "
            "protocol contributed by this project. It has no published "
            "blocking analysis and is not paper-proven.\n\n"
        )
        for name, caption in CAPTIONS.items():
            handle.write(f"## {name}\n\n{' '.join(caption.split())}\n\n")
    print("  figures/v2/captions.md")


def figures() -> None:
    records = load()
    print("Drawing figures ...")
    figure_a1(records)
    figure_a2(records)
    figure_b()
    figure_c(records)
    figure_d(records)
    figure_e(records)
    decision_examples()
    write_captions()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("collect", "all"):
        print("Collecting Adaptive V2 evaluation grid ...")
        collect()

    if mode in ("figures", "all"):
        figures()
