"""
FOCUSED EXPERIMENT: does queue-depth awareness help where V1 fails?

    python adaptive_v1_v2_compare.py --sets 100

Four arms - FIFO, LPP, Adaptive V1, Adaptive V2 - on the SAME task sets and
the SAME allocation plan, swept over alpha = {0.0, 0.1, ..., 1.0}.

Reporting only. No protocol, cost equation, allocation, generation or
offloading code is modified. Both adaptive versions are exercised in one
run by overriding Simulator.adaptive_policy after construction and before
run(); the policy object is consulted only inside _enter_adaptive_segment,
so this selects a version without altering any behaviour.

THE QUESTION
------------
V1 (SUSPEND iff alpha <= 0.8) is measurably worse than FIFO at alpha =
0.6, 0.7, 0.8 - it holds LPP past the measured FIFO/LPP crossover at
alpha ~ 0.55. Does V2's queue-depth awareness recover that region?

PREDICTION, STATED BEFORE RUNNING
---------------------------------
No, and for a structural reason rather than a tuning one.

V2 decides SPIN iff waiting_tasks <= alpha. A blocked request always has
at least the current lock holder ahead of it, so waiting_tasks is an
INTEGER >= 1. For any alpha < 1 the predicate 1 <= alpha is false, so V2
can never spin: it degenerates to pure LPP across the whole of
alpha in [0, 1), the 0.6-0.8 region included.

V1 also equals LPP there (0.6, 0.7, 0.8 all satisfy alpha <= 0.8). So the
two versions should be IDENTICAL in the region of interest, both equal to
LPP, and both below FIFO.

If that holds, the queue-depth INPUT is not what limits the rule in this
region - it is inert there. The binding constraint is the cost model:
suspend_cost = alpha * L is below spin_cost = waiting * L >= L whenever
alpha < 1, so suspension always looks cheaper regardless of how accurately
the queue is measured. The next change should target the suspension cost,
not the contention measurement.
"""

from __future__ import annotations

import argparse
import math
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from allocation import allocate_taskset
from config import Config
from generation import generate_taskset
from simulation import Simulator
from simulation.adaptive import AlphaOnlyPolicy, CostBasedPolicy

FIGURES = Path("figures")
RULE = "=" * 104

ALPHAS = [round(0.1 * i, 1) for i in range(11)]
FOCUS = (0.6, 0.7, 0.8)

BASE = dict(
    num_cores=16, u_norm=0.5, num_tasks=4, num_edge_servers=0,
    heavy_only=True, heavy_u_min=1.25, heavy_u_max=3.0,
    heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
    generation_attempts=800, nodes_per_task=(20, 50), edge_prob=0.1,
    periods=(2000, 4000, 6000), num_resources=4,
    accesses_per_resource=80, csp=0.15,
)

ARMS = ("fifo", "lpp", "v1", "v2")
LABEL = {"fifo": "FIFO spin", "lpp": "LPP suspension",
         "v1": "Adaptive V1 (alpha only)", "v2": "Adaptive V2 (queue depth)"}
COLOUR = {"fifo": "#2a78d6", "lpp": "#eb6834",
          "v1": "#1baf7a", "v2": "#8b5cf6"}
MARKER = {"fifo": "o", "lpp": "s", "v1": "^", "v2": "D"}

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "legend.frameon": False, "lines.linewidth": 1.9, "lines.markersize": 5.5,
    "font.family": "sans-serif", "figure.dpi": 140,
})


class LooseConfig(Config):
    def check(self):
        saved = self.csp
        self.csp = 0.5
        try:
            super().check()
        finally:
            self.csp = saved


def wilson(ok: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), 0.0, 1.0
    p = ok / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def err_bars(triples):
    ys, lo, hi = [], [], []
    for p, a, b in triples:
        v = 0.0 if p != p else p
        ys.append(v)
        lo.append(max(0.0, v - a))
        hi.append(max(0.0, b - v))
    return ys, [lo, hi]


@dataclass
class Point:
    alpha: float
    trials: int = 0
    ok: Dict[str, int] = field(default_factory=lambda: {a: 0 for a in ARMS})
    rd: Dict[str, List[float]] = field(
        default_factory=lambda: {a: [] for a in ARMS})
    share: Dict[str, List[float]] = field(
        default_factory=lambda: {"v1": [], "v2": []})
    depth: List[float] = field(default_factory=list)


def ratios(res):
    out = []
    for j in res.jobs:
        rel = j.absolute_deadline - j.release_time
        if j.response_time is not None and rel > 0:
            out.append(j.response_time / rel)
    return out


def run_arm(taskset, plan, arm, alpha):
    """One simulation. For v1/v2 the policy object is chosen explicitly."""

    protocol = "adaptive" if arm in ("v1", "v2") else arm

    sim = Simulator(
        taskset, horizon=taskset.hyperperiod, protocol=protocol,
        plan=plan, suspension_alpha=alpha,
    )

    if arm == "v1":
        sim.adaptive_policy = AlphaOnlyPolicy(alpha=alpha)
    elif arm == "v2":
        sim.adaptive_policy = CostBasedPolicy(alpha=alpha)

    return sim.run()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", type=int, default=100)
    args = parser.parse_args()

    print(RULE)
    print("FIFO vs LPP vs Adaptive V1 vs Adaptive V2 - dense alpha sweep")
    print(RULE)
    print(f"  {args.sets} task sets per alpha; all four arms share the SAME")
    print("  task sets and the SAME allocation plan")
    print("  V1: SUSPEND iff alpha <= 0.8        (queue depth unused)")
    print("  V2: SPIN    iff waiting <= alpha    (depth = holder + spinners"
          " + SQ + PQ)")
    print(f"  focus region: alpha in {FOCUS}")
    print()

    points: List[Point] = []

    for alpha in ALPHAS:
        pt = Point(alpha=alpha)

        for seed in range(1, args.sets + 1):
            try:
                taskset = generate_taskset(LooseConfig(seed=seed, **BASE))
            except ValueError:
                continue
            plan = allocate_taskset(taskset)
            if not plan.feasible:
                continue

            pt.trials += 1

            for arm in ARMS:
                res = run_arm(taskset, plan, arm, alpha)
                if not any(j.deadline_missed for j in res.jobs):
                    pt.ok[arm] += 1
                pt.rd[arm] += ratios(res)
                if arm in ("v1", "v2") and res.adaptive.total:
                    pt.share[arm].append(res.adaptive.spin_share)
                    if arm == "v2":
                        pt.depth += [
                            d.waiting_tasks for d in res.adaptive.decisions
                        ]

        points.append(pt)
        print(f"    alpha={alpha:<4} " + "  ".join(
            f"{a.upper()} {pt.ok[a]:>3}/{pt.trials:<3}" for a in ARMS))

    def mean(v):
        return st.mean(v) if v else float("nan")

    # ---------------- main table --------------------------------------
    print(f"\n{RULE}\nSCHEDULABILITY (observed, 95% Wilson CI)\n{RULE}")
    print(f"{'alpha':>6}  " + "  ".join(
        f"{a.upper():>16}" for a in ARMS))
    for p in points:
        row = f"{p.alpha:>6.1f}  "
        for a in ARMS:
            pr, lo, hi = wilson(p.ok[a], p.trials)
            row += f"{p.ok[a]:>3}/{p.trials:<3} [{lo*100:>3.0f},{hi*100:>3.0f}]  "
        print(row)

    print(f"\n{'alpha':>6}{'V1 %SPIN':>10}{'V2 %SPIN':>10}"
          f"{'V2 mean depth':>15}{'V2 max depth':>14}"
          f"{'FIFO R/D':>10}{'V1 R/D':>9}{'V2 R/D':>9}")
    for p in points:
        print(f"{p.alpha:>6.1f}{mean(p.share['v1'])*100:>9.1f}%"
              f"{mean(p.share['v2'])*100:>9.1f}%"
              f"{mean(p.depth):>15.2f}"
              f"{(max(p.depth) if p.depth else float('nan')):>14.0f}"
              f"{mean(p.rd['fifo']):>10.4f}{mean(p.rd['v1']):>9.4f}"
              f"{mean(p.rd['v2']):>9.4f}")

    # ---------------- the actual question ------------------------------
    print(f"\n{RULE}")
    print("THE QUESTION: does queue depth help where V1 fails "
          f"(alpha = {', '.join(str(f) for f in FOCUS)})?")
    print(RULE)
    print(f"  {'alpha':>6}{'FIFO':>8}{'LPP':>8}{'V1':>8}{'V2':>8}"
          f"{'V2 - V1':>10}{'V2 %SPIN':>11}   verdict")

    helped = tied = hurt = 0
    for p in points:
        if p.alpha not in FOCUS:
            continue
        d = p.ok["v2"] - p.ok["v1"]
        if d > 0:
            verdict, helped = "V2 BETTER", helped + 1
        elif d == 0:
            verdict, tied = "identical", tied + 1
        else:
            verdict, hurt = "V2 WORSE", hurt + 1
        print(f"  {p.alpha:>6.1f}{p.ok['fifo']:>8}{p.ok['lpp']:>8}"
              f"{p.ok['v1']:>8}{p.ok['v2']:>8}{d:>+10}"
              f"{mean(p.share['v2'])*100:>10.1f}%   {verdict}")

    print()
    if helped:
        print(f"  => queue depth HELPS at {helped}/{len(FOCUS)} focus points."
              " Refine the queue term.")
    elif tied == len(FOCUS):
        print("  => V2 is IDENTICAL to V1 across the focus region.")
        print("     Queue depth is INERT there: waiting_tasks is an integer")
        print("     >= 1, so 'SPIN iff waiting <= alpha' cannot fire for any")
        print("     alpha < 1 and V2 collapses to pure LPP.")
        print("     The limiting factor is the COST MODEL, not the")
        print("     contention measurement. Target suspend_cost next.")
    else:
        print(f"  => queue depth HURTS at {hurt}/{len(FOCUS)} focus points."
              "  Target the cost model, not the measurement.")

    # how far both sit from the better parent in that region
    print()
    for p in points:
        if p.alpha in FOCUS:
            best = max(p.ok["fifo"], p.ok["lpp"])
            print(f"  alpha={p.alpha}: best parent {best}, "
                  f"V1 {p.ok['v1']} ({p.ok['v1']-best:+d}), "
                  f"V2 {p.ok['v2']} ({p.ok['v2']-best:+d})")

    # ---------------- figure -------------------------------------------
    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    xs = [p.alpha for p in points]

    ax = axes[0]
    ax.axvspan(min(FOCUS) - 0.05, max(FOCUS) + 0.05, color="#f2c94c",
               alpha=0.16, zorder=0)
    ax.annotate("region where V1\nfails FIFO", xy=(0.7, 0.12),
                xycoords=("data", "axes fraction"), ha="center",
                fontsize=7.5, color=INK_2)
    for arm in ARMS:
        # V1 and V2 coincide over most of this range; offset V2 so both
        # remain visible rather than one hiding the other.
        off = 0.012 if arm == "v2" else 0.0
        ys, err = err_bars([wilson(p.ok[arm], p.trials) for p in points])
        ax.errorbar([x + off for x in xs], ys, yerr=err, color=COLOUR[arm],
                    marker=MARKER[arm], capsize=2.5, elinewidth=1.1,
                    label=LABEL[arm],
                    linestyle="--" if arm == "v2" else "-")
    ax.set_xlabel(r"suspension overhead ratio  $\alpha$")
    ax.set_ylabel("observed schedulability")
    ax.set_title("(a) Four arms, identical task sets")
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="lower left")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    ax.axvspan(min(FOCUS) - 0.05, max(FOCUS) + 0.05, color="#f2c94c",
               alpha=0.16, zorder=0)
    v2s = [mean(p.share["v2"]) for p in points]
    v1s = [mean(p.share["v1"]) for p in points]
    ax.plot(xs, v2s, color=COLOUR["v2"], marker="D", label="V2 SPIN share")
    ax.plot(xs, [1 - s for s in v2s], color=COLOUR["lpp"], marker="s",
            label="V2 SUSPEND share")
    ax.plot(xs, v1s, color=COLOUR["v1"], marker="^", linestyle=":",
            label="V1 SPIN share (reference)")
    ax.set_xlabel(r"suspension overhead ratio  $\alpha$")
    ax.set_ylabel("share of adaptive decisions")
    ax.set_title("(b) V2 mode split")
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="center left")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.suptitle(
        "Does queue-depth awareness help where the overhead-only rule fails?",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_adaptive_v1_vs_v2.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_adaptive_v1_vs_v2.png", bbox_inches="tight",
                dpi=200)
    plt.close(fig)
    print("\n  wrote figures/fig_adaptive_v1_vs_v2.pdf and .png")


if __name__ == "__main__":
    main()
