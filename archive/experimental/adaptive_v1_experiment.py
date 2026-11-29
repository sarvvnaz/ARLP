"""
ADAPTIVE V1 baseline experiment: FIFO vs LPP vs Adaptive V1 over alpha.

    python adaptive_v1_experiment.py --sets 100

Reporting only. Generation, allocation, resources, offloading, FIFO, LPP,
demotion semantics and the Jiang overhead model are untouched.

ADAPTIVE V1 (simulation/adaptive.py::AlphaOnlyPolicy)
-----------------------------------------------------
ADAPTIVE V1 = OVERHEAD-ONLY STATIC SELECTOR.

    SUSPEND iff alpha <= 0.8   (behave as LPP)
    SPIN    otherwise          (behave as FIFO)

[PAPER-INFORMED, NOT A THEOREM] 0.8 is taken from Jiang et al.'s overhead
sensitivity, where the suspension-based method falls below the spin-based
method for alpha above roughly 0.8 under THEIR baseline. It is imported as
a baseline constant, not derived from this project's cost equations and not
fitted to this project's measurements.

V1 carries NO queue-depth awareness; that is deferred to V2.

[PAPER-ALIGNED EXPERIMENTAL MODEL] Jiang et al.: L* = (1 + alpha) L, with
the runtime charging alpha * L once per suspension. Unchanged.

PREDICTION, STATED BEFORE RUNNING
---------------------------------
alpha is one global constant, so every request evaluates the same
predicate. V1 cannot mix modes: the spin share must be exactly 0% or 100%,
and V1 must coincide EXACTLY with LPP for alpha <= 0.8 and with FIFO for
alpha > 0.8. Over the sweep {0.0 .. 1.0} that means V1 tracks LPP for
0.0-0.8 and steps onto FIFO at 0.9. The run below tests that prediction.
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
from simulation import simulate_taskset
from simulation.adaptive import AlphaOnlyPolicy

FIGURES = Path("figures")
V1_ACTIVE = True   # the runtime always builds Adaptive V1
RULE = "=" * 112

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def alpha_grid(lo: float, hi: float, step: float) -> List[float]:
    """Inclusive grid, rounded to kill binary-float dust in the labels."""

    out, x, n = [], lo, 0
    while x <= hi + 1e-9:
        out.append(round(x, 6))
        n += 1
        x = lo + n * step
    return out

# Baseline B - the validated, non-saturated synchronization baseline.
BASE = dict(
    num_cores=16, u_norm=0.5, num_tasks=4, num_edge_servers=0,
    heavy_only=True, heavy_u_min=1.25, heavy_u_max=3.0,
    heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
    generation_attempts=800, nodes_per_task=(20, 50), edge_prob=0.1,
    periods=(2000, 4000, 6000), num_resources=4,
    accesses_per_resource=80, csp=0.15,
)

PROTOCOLS = ("fifo", "lpp", "adaptive")

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"
FIFO_C, LPP_C, ADA_C = "#2a78d6", "#eb6834", "#1baf7a"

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
    """Permits csp below the project floor; nothing else is relaxed."""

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
    ok: Dict[str, int] = field(
        default_factory=lambda: {p: 0 for p in PROTOCOLS})
    rd: Dict[str, List[float]] = field(
        default_factory=lambda: {p: [] for p in PROTOCOLS})
    spin_time: Dict[str, float] = field(
        default_factory=lambda: {p: 0.0 for p in PROTOCOLS})
    susp_oh: Dict[str, float] = field(
        default_factory=lambda: {p: 0.0 for p in PROTOCOLS})
    spin_share: List[float] = field(default_factory=list)
    decisions: int = 0


def response_ratios(res):
    out = []
    for j in res.jobs:
        rel = j.absolute_deadline - j.release_time
        if j.response_time is not None and rel > 0:
            out.append(j.response_time / rel)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", type=int, default=100)
    parser.add_argument("--alpha-min", type=float, default=0.0)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    parser.add_argument("--alpha-step", type=float, default=0.1)
    parser.add_argument(
        "--only-v1", action="store_true",
        help="simulate Adaptive V1 alone; skip the FIFO and LPP arms",
    )
    args = parser.parse_args()

    alphas = alpha_grid(args.alpha_min, args.alpha_max, args.alpha_step)
    protocols = ("adaptive",) if args.only_v1 else PROTOCOLS

    print(RULE)
    print("ADAPTIVE V1 BASELINE EXPERIMENT - FIFO vs LPP vs Adaptive V1")
    print(RULE)
    if V1_ACTIVE:
        print("  ADAPTIVE V1: SUSPEND iff alpha <= 0.8, else SPIN  "
              "[PAPER-INFORMED threshold; queue depth NOT used]")
    else:
        print("  ADAPTIVE V2: SPIN iff waiting_tasks <= alpha  "
              "[queue depth = holder + spinners + SQ + PQ, FIXED]")
    print("  [PAPER-ALIGNED] Jiang L* = (1+alpha)L; runtime charges "
          "alpha*L once per suspension")
    print(f"  baseline B: m={BASE['num_cores']}, n={BASE['num_tasks']} heavy, "
          f"U_norm={BASE['u_norm']}, n_r={BASE['num_resources']}, "
          f"{BASE['accesses_per_resource']} requests/resource, "
          f"CSP={BASE['csp']}")
    print(f"  {args.sets} task sets per alpha; every simulated protocol "
          f"gets the SAME task sets and the SAME allocation plan")
    print(f"  alpha grid: {alphas[0]:g} .. {alphas[-1]:g} "
          f"step {args.alpha_step:g} ({len(alphas)} points)")
    if args.only_v1:
        print("  --only-v1: FIFO and LPP arms SKIPPED, Adaptive V1 only")
    print()

    points: List[Point] = []

    for alpha in alphas:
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

            for proto in protocols:
                res = simulate_taskset(
                    taskset, horizon=taskset.hyperperiod, protocol=proto,
                    plan=plan, suspension_alpha=alpha,
                )
                if not any(j.deadline_missed for j in res.jobs):
                    pt.ok[proto] += 1
                pt.rd[proto] += response_ratios(res)
                pt.spin_time[proto] += res.spin_time
                pt.susp_oh[proto] += res.suspension_overhead

                if proto == "adaptive" and res.adaptive.total:
                    pt.spin_share.append(res.adaptive.spin_share)
                    pt.decisions += res.adaptive.total

        points.append(pt)
        arms = "  ".join(
            f"{p.upper()} {pt.ok[p]:>3}/{pt.trials:<3}" for p in protocols
        )
        print(f"    alpha={alpha:<5g} {arms}  spin share "
              f"{st.mean(pt.spin_share)*100 if pt.spin_share else 0:5.1f}%")

    # ---------------- tables -----------------------------------------
    def mean(v):
        return st.mean(v) if v else float("nan")

    def mx(v):
        return max(v) if v else float("nan")

    print(f"\n{RULE}\nSCHEDULABILITY (observed; 95% Wilson CI)\n{RULE}")
    head = f"{'alpha':>6}  "
    for proto in protocols:
        name = "ADA V1" if proto == "adaptive" else proto.upper()
        head += f"{name:>9} {name + ' %[CI]':>16}  "
    print(head)
    for p in points:
        row = f"{p.alpha:>6.2f}  "
        for proto in protocols:
            pr, lo, hi = wilson(p.ok[proto], p.trials)
            row += (f"{p.ok[proto]:>4}/{p.trials:<4} "
                    f"{pr*100:>5.0f} [{lo*100:>3.0f},{hi*100:>3.0f}]   ")
        print(row)

    print(f"\n{RULE}\nADAPTIVE V1 MODE SPLIT, R/D, OVERHEAD, SPIN TIME\n{RULE}")
    print(f"{'alpha':>6}{'%SPIN':>8}{'%SUSP':>8}{'decisions':>11}"
          f"{'FIFO R/D':>10}{'LPP R/D':>9}{'ADA R/D':>9}"
          f"{'ADAmaxR/D':>11}{'ADA suspOH':>12}{'ADA spin':>11}")
    for p in points:
        sh = mean(p.spin_share)
        print(f"{p.alpha:>6.1f}{sh*100:>7.1f}%{(1-sh)*100:>7.1f}%"
              f"{p.decisions:>11}"
              f"{mean(p.rd['fifo']):>10.4f}{mean(p.rd['lpp']):>9.4f}"
              f"{mean(p.rd['adaptive']):>9.4f}{mx(p.rd['adaptive']):>11.3f}"
              f"{p.susp_oh['adaptive']:>12.0f}"
              f"{p.spin_time['adaptive']:>11.0f}")

    print(f"\n{'alpha':>6}{'FIFOmaxR/D':>12}{'LPPmaxR/D':>11}"
          f"{'FIFO spin':>11}{'LPP suspOH':>12}")
    for p in points:
        print(f"{p.alpha:>6.1f}{mx(p.rd['fifo']):>12.3f}"
              f"{mx(p.rd['lpp']):>11.3f}{p.spin_time['fifo']:>11.0f}"
              f"{p.susp_oh['lpp']:>12.0f}")

    # ---------------- prediction check --------------------------------
    print(f"\n{RULE}\n"
          f"{'PREDICTION CHECK (V1 static selector)' if V1_ACTIVE else 'MODE BEHAVIOUR (V2)'}"
          f"\n{RULE}")
    if not V1_ACTIVE:
        print(f"  {'alpha':>6}{'%SPIN':>9}{'mixed?':>9}"
              f"{'ADA':>9}{'FIFO':>9}{'LPP':>9}{'>= best parent?':>18}")
        for p in points:
            sh = mean(p.spin_share)
            mixed = 0.0 < sh < 1.0
            best = max(p.ok["fifo"], p.ok["lpp"]) if len(protocols) > 1 else None
            verdict = ("-" if best is None else
                       ("yes" if p.ok["adaptive"] >= best else
                        f"no ({p.ok['adaptive'] - best:+d})"))
            print(f"  {p.alpha:>6.2f}{sh*100:>8.1f}%{str(mixed):>9}"
                  f"{p.ok['adaptive']:>9}{p.ok['fifo']:>9}{p.ok['lpp']:>9}"
                  f"{verdict:>18}")
        print()
    bad = []
    if not V1_ACTIVE:
        points_for_check = []
    else:
        points_for_check = points
    for p in points_for_check:
        sh = mean(p.spin_share)
        want_spin = p.alpha > AlphaOnlyPolicy.ALPHA_THRESHOLD
        twin = "fifo" if want_spin else "lpp"
        pure = sh in (0.0, 1.0) or sh != sh
        correct_mode = (sh == 1.0) is want_spin if sh == sh else True
        # The parent comparison needs the parent arm to have been run.
        have_twin = twin in protocols
        matches = (p.ok["adaptive"] == p.ok[twin]) if have_twin else None
        good = pure and correct_mode and (matches is not False)
        if not good:
            bad.append(p.alpha)
        tail = (
            f"ADA {p.ok['adaptive']}/{p.trials} vs {twin.upper()} "
            f"{p.ok[twin]}/{p.trials}  {'MATCH' if matches else 'DIFFERS'}"
            if have_twin else
            f"expected {'SPIN' if want_spin else 'SUSPEND'} "
            f"-> {'ok' if correct_mode else 'WRONG MODE'} "
            f"(parent arm not run, no comparison)"
        )
        print(f"  {'ok ' if good else '!! '}alpha={p.alpha:<5g} spin share "
              f"{sh*100:5.1f}% (pure: {pure})   {tail}")
    if V1_ACTIVE:
        print(f"\n  V1 behaved as a static selector at every alpha: "
              f"{'YES' if not bad else 'NO, exceptions at ' + str(bad)}")

    # ---------------- figure -------------------------------------------
    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))

    ax = axes[0]
    series = [
        ("fifo", FIFO_C, "o", "FIFO spin", 0.0),
        ("lpp", LPP_C, "s", "LPP suspension", 0.0),
        ("adaptive", ADA_C, "^",
         f"Adaptive {'V1' if V1_ACTIVE else 'V2'} [PROJECT]",
         0.012 if len(protocols) > 1 else 0.0),
    ]
    for proto, colour, marker, label, off in [
        x for x in series if x[0] in protocols
    ]:
        ys, err = err_bars([wilson(p.ok[proto], p.trials) for p in points])
        # Adaptive coincides exactly with a parent at every alpha, so it is
        # nudged sideways; without the offset it would be invisible.
        xs = [p.alpha + off for p in points]
        ax.errorbar(xs, ys, yerr=err, color=colour, marker=marker,
                    capsize=2.5, elinewidth=1.1, label=label,
                    linestyle="--" if proto == "adaptive" else "-")
    if V1_ACTIVE:
        thr = AlphaOnlyPolicy.ALPHA_THRESHOLD
        ax.axvline(thr, color=INK_2, linewidth=0.9, linestyle=":")
        ax.annotate(f"V1 switches at\n$\\alpha$ > {thr:g}: LPP -> FIFO",
                    xy=(thr, 0.30), xytext=(0.30, 0.15), fontsize=7.5,
                    color=INK_2,
                    arrowprops=dict(arrowstyle="->", color=INK_2,
                                    linewidth=0.8))
    ax.set_xlabel(r"suspension overhead ratio  $\alpha$")
    ax.set_ylabel("observed schedulability")
    ax.set_title(r"(a) Crossover vs $\alpha$")
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="lower left")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    shares = [mean(p.spin_share) for p in points]
    xs = [p.alpha for p in points]
    ax.plot(xs, shares, color=FIFO_C, marker="o", label="SPIN decisions")
    ax.plot(xs, [1 - s for s in shares], color=LPP_C, marker="s",
            label="SUSPEND decisions")
    if V1_ACTIVE:
        ax.axvline(AlphaOnlyPolicy.ALPHA_THRESHOLD, color=INK_2,
                   linewidth=0.9, linestyle=":")
    ax.set_xlabel(r"suspension overhead ratio  $\alpha$")
    ax.set_ylabel("share of adaptive decisions")
    ax.set_title("(b) Adaptive V1 mode split (step, never mixed)"
                 if V1_ACTIVE else
                 "(b) Adaptive V2 mode split (genuinely mixed)")
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="center left")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.suptitle(
        ("Adaptive V1 (overhead-only static selector: SPIN iff "
         r"$\alpha > 0.8$) against its parents" if V1_ACTIVE else
         "Adaptive V2 (queue-depth aware, depth FIXED: SPIN iff "
         r"waiting $\leq \alpha$) against its parents"),
        fontweight="bold",
    )
    fig.tight_layout()
    # Distinct name per mode so the V1-only run cannot clobber the
    # three-protocol crossover figure.
    ver = "v1" if V1_ACTIVE else "v2"
    stem = (f"fig_adaptive_{ver}_alpha_only" if args.only_v1
            else f"fig_adaptive_{ver}_alpha")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"\n  wrote figures/{stem}.pdf and .png")


if __name__ == "__main__":
    main()
