"""
FINAL THESIS FIGURES - publication quality.

    python thesis_figures.py                 # run everything, 100 sets
    python thesis_figures.py --only 4        # one figure
    python thesis_figures.py --reuse         # re-plot from cached CSV

REPORTING ONLY. Nothing in scheduling, locking, allocation, workload or
resource generation, offloading or the simulator is modified. This script
calls generate_taskset / allocate_taskset / simulate_taskset and plots.

FINAL ADAPTIVE POLICY = ADAPTIVE V1 (simulation/adaptive.py::AlphaOnlyPolicy)

    alpha <= 0.8  ->  LPP  / SUSPEND
    alpha >  0.8  ->  FIFO / SPIN

V1 is an overhead-aware STATIC PROTOCOL SELECTOR: it picks one parent
protocol for the whole run from alpha. It is NOT queue-depth aware and NOT
per-request contention-adaptive. The 0.8 threshold is PAPER-INFORMED (Jiang
et al.'s overhead sensitivity), NOT a theorem, and NOT fitted to this
project's measured crossover. No figure here uses the rejected V2 prototype.

THREE SUCCESS METRICS, KEPT DISTINCT
  allocation feasibility  the mapper found a placement meeting the deadline,
                          no locking modelled
  observed schedulability zero deadline misses in simulation
  (analytical schedulability from the paper blocking tests is not plotted;
   it reads 0% at these baselines and carries no information)

REPRODUCIBILITY
  100 task sets per point, seeds 1..100 inclusive, deterministic.
  Arms compared on one axis always receive the SAME task sets and, for
  protocol comparisons, the SAME allocation plan.
  Proportions carry 95% Wilson score intervals.
  Raw numbers -> results/*.csv ; parameters -> results/*_config.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from allocation import (
    ExecutionMode,
    allocate_taskset,
    offload_model_from_config,
)
from config import Config
from generation import generate_taskset
from simulation import simulate_taskset

FIGURES = Path("figures")
RESULTS = Path("results")
SETS = 100                      # overridden by --sets
SEEDS = range(1, SETS + 1)

# =====================================================================
# Publication style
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

# Colour + marker + linestyle, so grayscale printing stays readable.
STYLE = {
    "fifo":     dict(color="#1f4e9c", marker="o", linestyle="-"),
    "lpp":      dict(color="#c1440e", marker="s", linestyle="--"),
    "v1":       dict(color="#1b7f4b", marker="^", linestyle="-."),
    "alloc":    dict(color="#1f4e9c", marker="o", linestyle="-"),
    "observed": dict(color="#1b7f4b", marker="^", linestyle="--"),
    "local":    dict(color="#1f4e9c", marker="o", linestyle="-"),
    "edge":     dict(color="#c1440e", marker="s", linestyle="--"),
    "a":        dict(color="#1f4e9c", marker="o", linestyle="-"),
    "b":        dict(color="#c1440e", marker="s", linestyle="--"),
    "c":        dict(color="#6a3d9a", marker="D", linestyle="-"),
}
INK_2 = "#555555"


def curve(ax, xs, ys, key, label, yerr=None):
    """One series: colour + marker + dash, with lighter error bars."""
    s = STYLE[key]
    if yerr is not None:
        ax.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor=s["color"],
                    elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.55,
                    zorder=2)
    ax.plot(xs, ys, label=label, markeredgewidth=0.8,
            markerfacecolor="white", zorder=3, **s)


def pct_axis(ax, label="Schedulability (runtime)"):
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel(label)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"    figures/{name}.pdf  figures/{name}.png")


def wilson(ok, n, z=1.96):
    if n == 0:
        return float("nan"), 0.0, 100.0
    p = ok / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p * 100, max(0.0, (c - h) * 100), min(100.0, (c + h) * 100)


def bars(triples):
    lo, hi = [], []
    for p, a, b in triples:
        v = 0.0 if p != p else p
        lo.append(max(0.0, v - a))
        hi.append(max(0.0, b - v))
    return [lo, hi]


def mean(v):
    return st.mean(v) if v else float("nan")


def write_csv(name, rows):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"    results/{name}.csv")
    return path


def read_csv(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if v == "":
                r[k] = float("nan")
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def write_config(name, cfg):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}_config.json", "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)
    print(f"    results/{name}_config.json")


class LooseConfig(Config):
    """Permits csp below the project floor of 0.1; nothing else relaxed."""

    def check(self):
        saved = self.csp
        self.csp = 0.5
        try:
            super().check()
        finally:
            self.csp = saved


# =====================================================================
# Validated baselines
# =====================================================================

BASE_A = dict(                       # federated, no locking, no edge
    num_cores=16, u_norm=0.5, num_tasks=4, num_edge_servers=0,
    heavy_only=True, heavy_u_min=1.25, heavy_u_max=3.0,
    heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
    generation_attempts=800, nodes_per_task=(20, 50), edge_prob=0.1,
    periods=(2000, 4000, 6000), csp=0.1,
)
SWEEP_A = [0.35, 0.40, 0.45, 0.50, 0.525, 0.55, 0.575, 0.60, 0.65, 0.70, 0.75]

BASE_B = dict(                       # synchronization
    num_cores=16, u_norm=0.5, num_tasks=4, num_edge_servers=0,
    heavy_only=True, heavy_u_min=1.25, heavy_u_max=3.0,
    heavy_theta_range=(0.25, 0.6), heavy_core_limit=16,
    generation_attempts=800, nodes_per_task=(20, 50), edge_prob=0.1,
    periods=(2000, 4000, 6000), num_resources=4,
    accesses_per_resource=80, csp=0.15,
)
BASE_B_ALPHA = 1.0
SWEEP_B_REQ = [10, 30, 50, 80, 150]
SWEEP_B_CSP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SWEEP_B_ALPHA = [round(0.1 * i, 1) for i in range(17)]   # 0.0 .. 1.6

BASE_C = dict(                       # platform / offloading
    num_cores=8, num_tasks=4, cores_per_edge_server=8, csp=0.1,
)
C_SPEED, C_SERVERS, C_OFFLOAD = 2.0, 2, 0.25
SWEEP_C_UNORM = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FIG6_UNORM = 0.8
SWEEP_C_SPEED = [1.0, 1.25, 1.5, 1.75, 2.0, 3.0]

V1_THRESHOLD = 0.8


def ratios(res):
    out = []
    for j in res.jobs:
        rel = j.absolute_deadline - j.release_time
        if j.response_time is not None and rel > 0:
            out.append(j.response_time / rel)
    return out


def fingerprint(taskset):
    parts = []
    for t in taskset.tasks:
        parts.append(f"T{t.id}|p={t.period:.9f}")
        for n in sorted(t.real_nodes(), key=lambda n: n.id):
            parts.append(f"n{n.id}={n.wcet:.9f}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


# =====================================================================
# Figure 1 - federated schedulability under increasing load
# =====================================================================

def collect_fig1():
    rows = []
    for u in SWEEP_A:
        gen = alloc = simrun = simok = 0
        procs, rd = [], []
        for seed in SEEDS:
            try:
                ts = generate_taskset(Config(seed=seed, **{**BASE_A,
                                                           "u_norm": u}))
            except ValueError:
                continue
            gen += 1
            plan = allocate_taskset(ts)
            pl = list(plan.placements.values())
            if pl:
                procs.append(sum(p.num_processors for p in pl) / len(pl))
            if not plan.feasible:
                continue
            alloc += 1
            res = simulate_taskset(ts, horizon=ts.hyperperiod,
                                   protocol="none", plan=plan)
            simrun += 1
            if not any(j.deadline_missed for j in res.jobs):
                simok += 1
            rd += ratios(res)
        rows.append(dict(u_norm=u, generated=gen, alloc_ok=alloc,
                         sim_runs=simrun, sim_ok=simok,
                         procs_per_task=mean(procs), mean_rd=mean(rd)))
        print(f"    U_norm={u:<6g} alloc {alloc}/{gen}  obs {simok}/{simrun}")
    return rows


def plot_fig1(rows):
    xs = [r["u_norm"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), constrained_layout=True)

    ax = axes[0]
    a = [wilson(r["alloc_ok"], r["generated"]) for r in rows]
    o = [wilson(r["sim_ok"], r["generated"]) for r in rows]
    curve(ax, xs, [p for p, _, _ in a], "alloc", "Allocation feasibility",
          yerr=bars(a))
    curve(ax, xs, [p for p, _, _ in o], "observed", "Observed schedulability",
          yerr=bars(o))
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    pct_axis(ax, "Share of generated task sets")
    ax.set_title("(a) Allocation feasibility vs schedulability")
    ax.legend(loc="lower left")

    ax = axes[1]
    curve(ax, xs, [r["procs_per_task"] for r in rows], "c", None)
    cap = BASE_A["num_cores"]
    ax.axhline(cap, color=INK_2, linewidth=0.8, linestyle=":")
    ax.set_ylim(0, cap * 1.18)
    # Reference label parked in the empty upper-left, clear of the curve.
    ax.text(0.03, cap * 1.05, rf"Platform capacity $m={cap}$",
            fontsize=7.5, color=INK_2, transform=ax.get_yaxis_transform(),
            va="bottom")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_ylabel("Mean processors per task")
    ax.set_title("(b) Processor demand")

    ax = axes[2]
    # Only points with completed jobs; no line drawn across missing data.
    pts = [(r["u_norm"], r["mean_rd"]) for r in rows
           if r["mean_rd"] == r["mean_rd"]]
    curve(ax, [p[0] for p in pts], [p[1] for p in pts], "c", None)
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_ylabel(r"Mean $R/D$ of completed jobs")
    ax.set_title("(c) Observed response ratio")

    fig.suptitle("Federated schedulability under increasing normalized load "
                 "(no locking)")
    save(fig, "fig1_federated_load")


# =====================================================================
# Figures 2 and 3 - contention and critical-section demand
# =====================================================================

def collect_protocol_sweep(key, values):
    rows = []
    for v in values:
        over = ({"accesses_per_resource": int(v)} if key == "requests"
                else {"csp": v})
        ok = {"fifo": 0, "lpp": 0}
        rd = {"fifo": [], "lpp": []}
        trials = 0
        for seed in SEEDS:
            try:
                ts = generate_taskset(LooseConfig(seed=seed,
                                                  **{**BASE_B, **over}))
            except ValueError:
                continue
            plan = allocate_taskset(ts)
            if not plan.feasible:
                continue
            trials += 1
            for proto in ("fifo", "lpp"):
                res = simulate_taskset(
                    ts, horizon=ts.hyperperiod, protocol=proto, plan=plan,
                    suspension_alpha=BASE_B_ALPHA)
                if not any(j.deadline_missed for j in res.jobs):
                    ok[proto] += 1
                rd[proto] += ratios(res)
        rows.append(dict(**{key: v}, trials=trials,
                         fifo_ok=ok["fifo"], lpp_ok=ok["lpp"],
                         fifo_mean_rd=mean(rd["fifo"]),
                         lpp_mean_rd=mean(rd["lpp"])))
        print(f"    {key}={v:<6} FIFO {ok['fifo']}/{trials}  "
              f"LPP {ok['lpp']}/{trials}")
    return rows


def plot_protocol_sweep(rows, key, xlabel, title, name, logx=False):
    xs = [r[key] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.4), constrained_layout=True)
    for arm, label in (("fifo", "FIFO spin"), ("lpp", "LPP suspension")):
        w = [wilson(r[f"{arm}_ok"], r["trials"]) for r in rows]
        curve(ax, xs, [p for p, _, _ in w], arm, label, yerr=bars(w))
    ax.set_xlabel(xlabel)
    pct_axis(ax)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.minorticks_off()
    ax.legend(loc="lower left")
    ax.set_title(title)
    save(fig, name)


# =====================================================================
# Figure 4 - Adaptive V1 sensitivity to suspension overhead
# =====================================================================

def collect_fig4():
    rows = []
    for alpha in SWEEP_B_ALPHA:
        ok = {"fifo": 0, "lpp": 0, "v1": 0}
        rd = {"fifo": [], "lpp": [], "v1": []}
        trials, shares = 0, []
        for seed in SEEDS:
            try:
                ts = generate_taskset(LooseConfig(seed=seed, **BASE_B))
            except ValueError:
                continue
            plan = allocate_taskset(ts)
            if not plan.feasible:
                continue
            trials += 1
            for arm, proto in (("fifo", "fifo"), ("lpp", "lpp"),
                               ("v1", "adaptive")):
                res = simulate_taskset(
                    ts, horizon=ts.hyperperiod, protocol=proto, plan=plan,
                    suspension_alpha=alpha)
                if not any(j.deadline_missed for j in res.jobs):
                    ok[arm] += 1
                rd[arm] += ratios(res)
                if arm == "v1" and res.adaptive.total:
                    shares.append(res.adaptive.spin_share)
        rows.append(dict(alpha=alpha, trials=trials, fifo_ok=ok["fifo"],
                         lpp_ok=ok["lpp"], v1_ok=ok["v1"],
                         v1_spin_share=mean(shares) * 100,
                         fifo_mean_rd=mean(rd["fifo"]),
                         lpp_mean_rd=mean(rd["lpp"]),
                         v1_mean_rd=mean(rd["v1"])))
        print(f"    alpha={alpha:<4} FIFO {ok['fifo']}/{trials}  "
              f"LPP {ok['lpp']}/{trials}  V1 {ok['v1']}/{trials}  "
              f"spin {mean(shares)*100:.0f}%")
    return rows


def plot_fig4(rows):
    xs = [r["alpha"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2),
                             constrained_layout=True)

    ax = axes[0]
    # Subtle band: sampled region where FIFO already leads but V1 still
    # selects LPP. Drawn behind everything, explained in the caption.
    ax.axvspan(0.6, 0.8, color="#b0b0b0", alpha=0.13, lw=0, zorder=0)
    ax.axvline(V1_THRESHOLD, color=INK_2, linewidth=0.9, linestyle=":",
               zorder=1, label=r"V1 threshold  $\alpha=0.8$")
    for arm, label in (("fifo", "FIFO spin"), ("lpp", "LPP suspension"),
                       ("v1", "Adaptive V1")):
        w = [wilson(r[f"{arm}_ok"], r["trials"]) for r in rows]
        curve(ax, xs, [p for p, _, _ in w], arm, label, yerr=bars(w))
    ax.set_xlabel(r"Suspension overhead ratio  $\alpha$")
    pct_axis(ax)
    ax.set_xlim(-0.05, 1.65)
    # No floating annotation: the threshold line and the shaded band are
    # explained through the legend and the caption, so nothing can land on
    # a curve or an error bar.
    ax.legend(loc="lower left")
    ax.set_title("(a) Runtime schedulability")

    ax = axes[1]
    spin = [r["v1_spin_share"] for r in rows]
    ax.axvline(V1_THRESHOLD, color=INK_2, linewidth=0.8, linestyle=":",
               zorder=1)
    curve(ax, xs, spin, "fifo", "SPIN (FIFO)")
    curve(ax, xs, [100 - s for s in spin], "lpp", "SUSPEND (LPP)")
    ax.set_xlabel(r"Suspension overhead ratio  $\alpha$")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Share of blocked requests")
    ax.set_xlim(-0.05, 1.65)
    ax.legend(loc="center left")
    ax.set_title("(b) V1 selected synchronization mode")

    fig.suptitle("Adaptive V1 sensitivity to suspension overhead "
                 "(FIFO, LPP and Adaptive V1)")
    save(fig, "fig4_adaptive_v1_alpha")


# =====================================================================
# Figure 5 - whole-task edge offloading
# =====================================================================

def collect_fig5():
    rows = []
    for u in SWEEP_C_UNORM:
        rec = dict(u_norm=u)
        digests = {}
        for arm, servers in (("local", 0), ("edge", C_SERVERS)):
            gen = alloc = simok = simrun = 0
            rd, loc, off, seq, fed = [], [], [], [], []
            digest = []
            for seed in SEEDS:
                cfg = Config(seed=seed, u_norm=u, num_edge_servers=servers,
                             edge_speeds=(C_SPEED,),
                             offload_factor=C_OFFLOAD, **BASE_C)
                try:
                    ts = generate_taskset(cfg)
                except ValueError:
                    continue
                gen += 1
                digest.append(fingerprint(ts))
                plan = allocate_taskset(
                    ts, offload=offload_model_from_config(cfg))
                pl = list(plan.placements.values())
                if pl:
                    n = len(pl)
                    nloc = sum(1 for p in pl if p.server_id is None)
                    nfed = sum(1 for p in pl
                               if p.execution_mode is ExecutionMode.FEDERATED)
                    loc.append(nloc / n * 100)
                    off.append((n - nloc) / n * 100)
                    fed.append(nfed / n * 100)
                    seq.append((n - nfed) / n * 100)
                if not plan.feasible:
                    continue
                alloc += 1
                res = simulate_taskset(ts, horizon=ts.hyperperiod,
                                       protocol="none", plan=plan)
                simrun += 1
                if not any(j.deadline_missed for j in res.jobs):
                    simok += 1
                rd += ratios(res)
            digests[arm] = digest
            rec.update({
                f"{arm}_generated": gen, f"{arm}_alloc_ok": alloc,
                f"{arm}_sim_ok": simok, f"{arm}_mean_rd": mean(rd),
            })
            if arm == "edge":
                rec.update(pct_local=mean(loc), pct_offloaded=mean(off),
                           pct_sequential=mean(seq), pct_federated=mean(fed))
        rec["same_workload"] = digests["local"] == digests["edge"]
        rows.append(rec)
        print(f"    U_norm={u:<5g} local {rec['local_alloc_ok']}"
              f"/{rec['local_generated']}   local+edge "
              f"{rec['edge_alloc_ok']}/{rec['edge_generated']}   "
              f"same workload: {rec['same_workload']}")
    return rows


def plot_fig5(rows):
    xs = [r["u_norm"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4),
                             constrained_layout=True)

    ax = axes[0][0]
    for arm, label in (("local", "Local only"), ("edge", "Local + Edge")):
        w = [wilson(r[f"{arm}_alloc_ok"], r[f"{arm}_generated"])
             for r in rows]
        curve(ax, xs, [p for p, _, _ in w], arm, label, yerr=bars(w))
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    pct_axis(ax, "Allocation feasibility")
    ax.legend(loc="lower left")
    ax.set_title("(a) Allocation feasibility")

    ax = axes[0][1]
    curve(ax, xs, [r["pct_local"] for r in rows], "a", "Local")
    curve(ax, xs, [r["pct_offloaded"] for r in rows], "b", "Offloaded")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    pct_axis(ax, "Share of tasks")
    ax.legend(loc="center left")
    ax.set_title("(b) Placement, local+edge arm")

    ax = axes[1][0]
    curve(ax, xs, [r["pct_sequential"] for r in rows], "a", "Sequential")
    curve(ax, xs, [r["pct_federated"] for r in rows], "b", "Federated")
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    pct_axis(ax, "Share of tasks")
    ax.legend(loc="center left")
    ax.set_title("(c) Execution mode, local+edge arm")

    ax = axes[1][1]
    for arm, label in (("local", "Local only"), ("edge", "Local + Edge")):
        pts = [(r["u_norm"], r[f"{arm}_mean_rd"]) for r in rows
               if r[f"{arm}_mean_rd"] == r[f"{arm}_mean_rd"]]
        curve(ax, [p[0] for p in pts], [p[1] for p in pts], arm, label)
    ax.set_xlabel(r"Normalized utilization  $U_{\mathrm{norm}}$")
    ax.set_ylabel(r"Mean $R/D$ of completed jobs")
    ax.legend(loc="upper left")
    ax.set_title("(d) Observed response ratio")

    fig.suptitle("Benefit of whole-task edge offloading under increasing "
                 "load (no locking)")
    save(fig, "fig5_edge_offloading")


# =====================================================================
# Figure 6 - edge processor speed sensitivity
# =====================================================================

def collect_fig6():
    rows = []
    for speed in SWEEP_C_SPEED:
        gen = alloc = simok = simrun = 0
        rd, off = [], []
        digest = []
        for seed in SEEDS:
            cfg = Config(seed=seed, u_norm=FIG6_UNORM,
                         num_edge_servers=C_SERVERS, edge_speeds=(speed,),
                         offload_factor=C_OFFLOAD, **BASE_C)
            try:
                ts = generate_taskset(cfg)
            except ValueError:
                continue
            gen += 1
            digest.append(fingerprint(ts))
            plan = allocate_taskset(ts,
                                    offload=offload_model_from_config(cfg))
            pl = list(plan.placements.values())
            if pl:
                off.append(sum(1 for p in pl if p.server_id is not None)
                           / len(pl) * 100)
            if not plan.feasible:
                continue
            alloc += 1
            res = simulate_taskset(ts, horizon=ts.hyperperiod,
                                   protocol="none", plan=plan)
            simrun += 1
            if not any(j.deadline_missed for j in res.jobs):
                simok += 1
            rd += ratios(res)
        rows.append(dict(edge_speed=speed, generated=gen, alloc_ok=alloc,
                         sim_ok=simok, pct_offloaded=mean(off),
                         mean_rd=mean(rd), digest=digest[0] if digest else ""))
        print(f"    speed={speed:<5g} alloc {alloc}/{gen}  "
              f"offloaded {mean(off):.1f}%")
    same = len({r["digest"] for r in rows}) == 1
    for r in rows:
        r["same_workload"] = same
    print(f"    same workload at every speed: {same}")
    return rows


def plot_fig6(rows):
    xs = list(range(len(rows)))
    labels = [f"{r['edge_speed']:g}" for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9),
                             constrained_layout=True)

    ax = axes[0]
    w = [wilson(r["alloc_ok"], r["generated"]) for r in rows]
    curve(ax, xs, [p for p, _, _ in w], "a", None, yerr=bars(w))
    pct_axis(ax, "Allocation feasibility")
    ax.set_title("(a) Allocation feasibility")

    ax = axes[1]
    curve(ax, xs, [r["pct_offloaded"] for r in rows], "b", None)
    pct_axis(ax, "Tasks offloaded")
    ax.set_title("(b) Offloaded share")

    ax = axes[2]
    pts = [(x, r["mean_rd"]) for x, r in zip(xs, rows)
           if r["mean_rd"] == r["mean_rd"]]
    curve(ax, [p[0] for p in pts], [p[1] for p in pts], "c", None)
    ax.set_ylabel(r"Mean $R/D$ of completed jobs")
    ax.set_title("(c) Observed response ratio")

    for ax in axes:
        ax.set_xlabel(r"Edge speed / local speed")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)

    fig.suptitle("Edge-speed sensitivity under whole-task offloading "
                 "(no locking)")
    save(fig, "fig6_edge_speed")


# =====================================================================
# Captions and the experiment summary table
# =====================================================================

CAPTIONS = {
1: """**Figure 1. Federated schedulability under increasing normalized load.**
Normalized utilization $U_{norm}$ is swept over 0.35-0.75 on a local-only
platform of $m=16$ identical processors running $n=4$ heavy DAG tasks
($U_i>1$, $U_i\\in[1.25,3.0]$, $\\theta=L/D\\in[0.25,0.6]$, CSP $=0.1$); no
locking protocol is active. 100 task sets per point, seeds 1-100. Error
bars are 95% Wilson score intervals. (a) Allocation feasibility (the
mapper's analytical acceptance) and observed schedulability (zero deadline
misses in simulation), both over all generated task sets; the two coincide
at every point, so runtime execution agrees exactly with allocation
acceptance. (b) Mean dedicated processors requested per task against the
platform capacity $m=16$. (c) Mean $R/D$ over completed jobs, plotted only
where accepted task sets exist. Schedulability collapses between
$U_{norm}=0.525$ and $0.65$ as per-task processor demand grows.""",

2: """**Figure 2. Schedulability under increasing resource contention.**
Total requests per resource $N_q$ is swept over {10,30,50,80,150} with
$m=16$, $n=4$ heavy tasks, $U_{norm}=0.5$, $n_r=4$ resources, CSP $=0.15$
and suspension overhead $\\alpha=1.0$. 100 task sets per point, seeds
1-100; both protocols receive the same task sets and the same lock-free
allocation plan. Error bars are 95% Wilson score intervals. FIFO spin
degrades gently (100%-83%) while LPP suspension falls to 31%, because each
suspension inflates the critical section to $(1+\\alpha)L$ and lengthens
blocking for every request queued behind it. At $\\alpha=1$ Adaptive V1
selects FIFO and therefore coincides exactly with the FIFO curve; it is
not drawn separately.""",

3: """**Figure 3. Schedulability under increasing critical-section demand.**
CSP, the fraction of each vertex's WCET executed inside critical sections,
is swept over 0.05-0.30 with $m=16$, $n=4$ heavy tasks, $U_{norm}=0.5$,
$n_r=4$, 80 requests per resource and $\\alpha=1.0$. 100 task sets per
point, seeds 1-100; identical task sets and identical allocation plan for
both protocols. Error bars are 95% Wilson score intervals. Longer
lock-holding times favour spinning throughout: LPP reaches 0% by CSP
$=0.25$ while FIFO still schedules 30%. At $\\alpha=1$ Adaptive V1 selects
FIFO and therefore coincides exactly with the FIFO curve; it is not drawn
separately.""",

4: """**Figure 4. Adaptive V1 sensitivity to suspension overhead.**
The suspension overhead ratio $\\alpha$ is swept over 0.0-1.6 in steps of
0.1 with $m=16$, $n=4$ heavy tasks, $U_{norm}=0.5$, $n_r=4$, 80 requests
per resource and CSP $=0.15$. 100 task sets per point, seeds 1-100; all
three arms receive the same task sets and the same lock-free allocation
plan. Error bars in (a) are 95% Wilson score intervals. Adaptive V1 is an
overhead-aware static protocol selector: it chooses LPP for
$\\alpha\\le0.8$ and FIFO above, as panel (b) shows; it is not queue-depth
aware and does not adapt per request. The 0.8 threshold (dotted line) is
paper-informed, taken from Jiang et al.'s overhead sensitivity; it is not
a universal theorem and is not fitted to this workload. For this workload
FIFO becomes empirically preferable between $\\alpha=0.5$ and $0.6$, while
V1 continues to select LPP through $\\alpha=0.8$ (shaded band), sacrificing
schedulability there; above the threshold V1 reproduces FIFO exactly.""",

5: """**Figure 5. Benefit of whole-task edge offloading under increasing load.**
Normalized utilization $U_{norm}$ is swept over 0.4-1.0 on $m=8$ local
processors with a mixed RandFixedSum workload of $n=4$ tasks, CSP $=0.1$
and no locking. The local-only arm has no edge server; the local+edge arm
adds 2 edge servers of 8 processors at 2.0x local speed with offload
factor 0.25. Offloading is whole-task only: an offloaded DAG runs entirely
on one server, so no node-level communication is modelled. 100 task sets
per point, seeds 1-100; both arms receive byte-identical task sets,
verified by hashing the generated workload. Error bars in (a) are 95%
Wilson score intervals. (b) and (c) are two independent partitions of the
same tasks in the local+edge arm - placement and execution mode - and are
shown separately so they are not read as one four-way split. (d) plots
mean $R/D$ over completed jobs; no local-only task set was accepted beyond
$U_{norm}=0.7$, so that series terminates there. Edge access sustains
90-100% schedulability where local-only falls to 0%.""",

6: """**Figure 6. Sensitivity to edge processor speed.**
Edge processor speed relative to local is swept over {1.0, 1.25, 1.5,
1.75, 2.0, 3.0} at fixed $U_{norm}=0.8$, with $m=8$ local processors, 2
edge servers of 8 processors, $n=4$ tasks, offload factor 0.25, CSP $=0.1$
and no locking. $U_{norm}=0.8$ is used rather than 0.5 because at 0.5 this
sweep is saturated at 100% for every speed above 1.0. 100 task sets per
point, seeds 1-100; the task sets are byte-identical at every speed, so
only the platform changes. Error bars in (a) are 95% Wilson score
intervals. The speed range is a project sensitivity range for our
related-platform specialization of the heterogeneous processor model and
is not sourced from Voudouris et al. Faster edge processors raise
schedulability from 24% to 100%, raise the offloaded share from 13% to
89%, and lower mean $R/D$ monotonically.""",
}

SUMMARY = [
    dict(figure=1,
         research_question="Does federated allocation remain feasible as "
                           "load approaches platform capacity?",
         independent_variable="U_norm (normalized utilization)",
         values_swept="0.35, 0.40, 0.45, 0.50, 0.525, 0.55, 0.575, 0.60, "
                      "0.65, 0.70, 0.75",
         fixed_parameters="m=16 local, n=4 heavy tasks, U_i in [1.25,3.0], "
                          "theta in [0.25,0.6], 20-50 nodes, p=0.1, "
                          "T in {2000,4000,6000}, CSP=0.1, no edge",
         arms="no locking (protocol=none)",
         task_sets=SETS, seed_policy="seeds 1-100, deterministic",
         primary_metric="allocation feasibility (%)",
         secondary_metrics="observed schedulability, processors/task, mean R/D",
         ci_method="95% Wilson score interval",
         png="figures/fig1_federated_load.png",
         pdf="figures/fig1_federated_load.pdf",
         csv="results/fig1_federated_load.csv"),
    dict(figure=2,
         research_question="How do spin and suspension protocols respond to "
                           "rising resource contention?",
         independent_variable="N_q (total requests per resource)",
         values_swept="10, 30, 50, 80, 150",
         fixed_parameters="m=16, n=4 heavy, U_norm=0.5, n_r=4, CSP=0.15, "
                          "alpha=1.0, no edge",
         arms="FIFO spin, LPP suspension (Adaptive V1 == FIFO at alpha=1)",
         task_sets=SETS, seed_policy="seeds 1-100, same sets and same plan "
                                     "for both arms",
         primary_metric="observed schedulability (%)",
         secondary_metrics="mean R/D",
         ci_method="95% Wilson score interval",
         png="figures/fig2_contention.png",
         pdf="figures/fig2_contention.pdf",
         csv="results/fig2_contention.csv"),
    dict(figure=3,
         research_question="How do the protocols respond to more execution "
                           "held under locks?",
         independent_variable="CSP (fraction of vertex WCET in critical "
                              "sections)",
         values_swept="0.05, 0.10, 0.15, 0.20, 0.25, 0.30",
         fixed_parameters="m=16, n=4 heavy, U_norm=0.5, n_r=4, 80 requests/"
                          "resource, alpha=1.0, no edge",
         arms="FIFO spin, LPP suspension (Adaptive V1 == FIFO at alpha=1)",
         task_sets=SETS, seed_policy="seeds 1-100, same sets and same plan "
                                     "for both arms",
         primary_metric="observed schedulability (%)",
         secondary_metrics="mean R/D",
         ci_method="95% Wilson score interval",
         png="figures/fig3_critical_section.png",
         pdf="figures/fig3_critical_section.pdf",
         csv="results/fig3_critical_section.csv"),
    dict(figure=4,
         research_question="How does Adaptive V1 behave as suspension "
                           "overhead rises, and where does it switch?",
         independent_variable="alpha (suspension overhead ratio)",
         values_swept="0.0 to 1.6 in steps of 0.1",
         fixed_parameters="m=16, n=4 heavy, U_norm=0.5, n_r=4, 80 requests/"
                          "resource, CSP=0.15, no edge",
         arms="FIFO spin, LPP suspension, Adaptive V1",
         task_sets=SETS, seed_policy="seeds 1-100, same sets and same plan "
                                     "for all three arms",
         primary_metric="observed schedulability (%)",
         secondary_metrics="V1 spin/suspend share, mean R/D",
         ci_method="95% Wilson score interval",
         png="figures/fig4_adaptive_v1_alpha.png",
         pdf="figures/fig4_adaptive_v1_alpha.pdf",
         csv="results/fig4_adaptive_v1_alpha.csv"),
    dict(figure=5,
         research_question="Does whole-task edge offloading extend the "
                           "schedulable load range?",
         independent_variable="U_norm (normalized utilization)",
         values_swept="0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0",
         fixed_parameters="m=8 local, n=4 mixed RandFixedSum tasks, CSP=0.1, "
                          "8 cores/edge server, edge speed 2.0x, offload "
                          "factor 0.25, whole-task offloading, no locking",
         arms="local only (0 edge servers), local+edge (2 edge servers)",
         task_sets=SETS, seed_policy="seeds 1-100, byte-identical task sets "
                                     "in both arms (hash-verified)",
         primary_metric="allocation feasibility (%)",
         secondary_metrics="% local, % offloaded, % sequential, % federated, "
                           "mean R/D",
         ci_method="95% Wilson score interval",
         png="figures/fig5_edge_offloading.png",
         pdf="figures/fig5_edge_offloading.pdf",
         csv="results/fig5_edge_offloading.csv"),
    dict(figure=6,
         research_question="How sensitive is offloading benefit to edge "
                           "processor speed?",
         independent_variable="edge speed / local speed",
         values_swept="1.0, 1.25, 1.5, 1.75, 2.0, 3.0",
         fixed_parameters="m=8 local, n=4 mixed tasks, U_norm=0.8, 2 edge "
                          "servers x 8 cores, offload factor 0.25, CSP=0.1, "
                          "no locking",
         arms="local+edge only (single platform arm)",
         task_sets=SETS, seed_policy="seeds 1-100, byte-identical task sets "
                                     "at every speed (hash-verified)",
         primary_metric="allocation feasibility (%)",
         secondary_metrics="% offloaded, mean R/D",
         ci_method="95% Wilson score interval",
         png="figures/fig6_edge_speed.png",
         pdf="figures/fig6_edge_speed.pdf",
         csv="results/fig6_edge_speed.csv"),
]


def write_captions():
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "captions.md", "w") as fh:
        fh.write("# Final thesis figure captions\n\n")
        for n in sorted(CAPTIONS):
            fh.write(CAPTIONS[n].strip() + "\n\n")
    print("    results/captions.md")


def write_summary():
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "experiment_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SUMMARY[0].keys()))
        w.writeheader()
        w.writerows(SUMMARY)
    cols = list(SUMMARY[0].keys())
    with open(RESULTS / "experiment_summary.md", "w") as fh:
        fh.write("# Final experiment summary\n\n")
        fh.write("| " + " | ".join(c.replace("_", " ") for c in cols) + " |\n")
        fh.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for row in SUMMARY:
            fh.write("| " + " | ".join(
                str(row[c]).replace("\n", " ") for c in cols) + " |\n")
    print("    results/experiment_summary.csv  results/experiment_summary.md")


# =====================================================================

FIGS = {
    1: ("fig1_federated_load", collect_fig1, plot_fig1),
    2: ("fig2_contention",
        lambda: collect_protocol_sweep("requests", SWEEP_B_REQ),
        lambda rows: plot_protocol_sweep(
            rows, "requests", r"Total requests per resource  $N_q$",
            "Schedulability under increasing resource contention "
            r"(FIFO vs LPP, $\alpha=1.0$)",
            "fig2_contention", logx=True)),
    3: ("fig3_critical_section",
        lambda: collect_protocol_sweep("csp", SWEEP_B_CSP),
        lambda rows: plot_protocol_sweep(
            rows, "csp", "Critical-section proportion  CSP",
            "Schedulability under increasing critical-section demand "
            r"(FIFO vs LPP, $\alpha=1.0$)",
            "fig3_critical_section")),
    4: ("fig4_adaptive_v1_alpha", collect_fig4, plot_fig4),
    5: ("fig5_edge_offloading", collect_fig5, plot_fig5),
    6: ("fig6_edge_speed", collect_fig6, plot_fig6),
}

CONFIGS = {
    1: dict(baseline="A (federated, no locking)", base=BASE_A,
            sweep={"u_norm": SWEEP_A}, sets=SETS, seeds="1..100"),
    2: dict(baseline="B (synchronization)", base=BASE_B,
            alpha=BASE_B_ALPHA, sweep={"accesses_per_resource": SWEEP_B_REQ},
            sets=SETS, seeds="1..100"),
    3: dict(baseline="B (synchronization)", base=BASE_B,
            alpha=BASE_B_ALPHA, sweep={"csp": SWEEP_B_CSP},
            sets=SETS, seeds="1..100"),
    4: dict(baseline="B (synchronization)", base=BASE_B,
            sweep={"alpha": SWEEP_B_ALPHA}, sets=SETS, seeds="1..100",
            adaptive_policy="AlphaOnlyPolicy (V1)",
            v1_threshold=V1_THRESHOLD),
    5: dict(baseline="C (platform/offloading)", base=BASE_C,
            edge_servers=C_SERVERS, edge_speed=C_SPEED,
            offload_factor=C_OFFLOAD, sweep={"u_norm": SWEEP_C_UNORM},
            sets=SETS, seeds="1..100"),
    6: dict(baseline="C (platform/offloading)", base=BASE_C,
            edge_servers=C_SERVERS, offload_factor=C_OFFLOAD,
            u_norm=FIG6_UNORM, sweep={"edge_speed": SWEEP_C_SPEED},
            sets=SETS, seeds="1..100"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=int, default=100,
                    help="task sets per point (default 100)")
    ap.add_argument("--only", type=int, choices=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--reuse", action="store_true",
                    help="re-plot from cached results/*.csv without "
                         "re-simulating")
    args = ap.parse_args()

    global SETS, SEEDS
    SETS = args.sets
    SEEDS = range(1, SETS + 1)
    for row in SUMMARY:
        row["task_sets"] = SETS

    print("=" * 72)
    print("FINAL THESIS FIGURES")
    print("=" * 72)
    print("  Final adaptive policy: Adaptive V1 (AlphaOnlyPolicy)")
    print("    alpha <= 0.8 -> LPP / SUSPEND;  alpha > 0.8 -> FIFO / SPIN")
    print("  Overhead-aware static protocol selector; not queue-depth aware.")
    print(f"  {SETS} task sets per point, seeds 1..{SETS}, 95% Wilson CIs.")
    print()

    wanted = [args.only] if args.only else sorted(FIGS)
    for n in wanted:
        name, collect, plot = FIGS[n]
        print(f"[{n}] {name}")
        rows = read_csv(name) if args.reuse else None
        if rows is None:
            rows = collect()
            write_csv(name, rows)
            write_config(name, CONFIGS[n])
        else:
            print(f"    reusing results/{name}.csv")
        plot(rows)
        print()

    write_captions()
    write_summary()
    print("\ndone")


if __name__ == "__main__":
    main()
