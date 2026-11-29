# Run and interpret the experiments

Run these commands from the repository root after installing `requirements.txt`.

```sh
python run_experiment.py --sets 3 --output results/run_smoke
python run_experiment.py --sets 100 --seed 1 --output results/run_edge
python run_experiment.py --sets 100 --seed 1 --edge-servers 0 --output results/run_local
```

Use a fresh output directory for each run. Run `python run_experiment.py --help` for controls including workload, resource requests, critical-section share, and suspension overhead. The default setup has eight local cores, two eight-core edge servers at twice local speed, four tasks, and four resources. It uses normalized load 0.50, 80 requests per resource, a critical-section share of 0.10, α = 1, CCR = 0.5, and γ = 0.25.

The runner generates each task set and placement once per seed, then uses that input for all four policies. The commands above run the current implementation. Reproducing any submitted thesis sweep would also require its full experiment configuration and matching implementation.

| Output | What to look for |
|---|---|
| `config.json` | Settings and seed range |
| `raw.csv` | One row per seed and protocol, including whether allocation succeeded, whether the simulation ran, deadline misses, and decision counts |
| `summary.csv` | Allocation feasibility and overall success as shares of all generated sets. Conditional schedulability uses only sets that passed allocation. |

The [saved smoke runs](../results/) check execution with small seed counts. The [transfer regression tests](../tests/test_offload_completion.py) check that transfer is charged per released job and that the original deadline still applies.

## Figure sources

The case-study images come directly from the submitted thesis PDF. They are preserved as historical figures from that evaluation.

| Figure | Thesis location | Setup and metric |
|---|---|---|
| [ARLP decision flow](figures/arlp-decision.png) | Fig. 3-1, p. 50 | Design diagram. It shows lock handling and the policy decision. |
| [Edge feasibility](figures/edge-feasibility.png) | Fig. 4-2, p. 57 | Local-only versus local-plus-edge allocation feasibility as normalized load varies from 0.40 to 1.00. 100 generated task sets per point. |
| [Initial choice to spin](figures/edge-spin-choice.png) | Fig. 4-8, p. 63 | Local-plus-edge overhead sweep. Share of initial ARLP decisions that choose spinning. 100 generated task sets per point. |
| [Critical-section sweep](figures/critical-section-sweep.png) | Fig. 4-11, p. 67 | Local-plus-edge observed schedulability for all four policies as critical-section share varies from 0.10 to 0.50. 100 generated task sets per point. |

The archive contains [earlier scripts](../archive/) and [cached data](../archive/results/). Exact matches between archived datasets and the submitted plots are unverified. See the [transfer correction](../archive/docs/CHANGES.md) when interpreting the historical edge results.

## What the model covers

Jobs release synchronously and periodically over one hyperperiod. Offloading is a fixed delay, and shared-resource ownership is abstracted without network lock-message latency. Observed schedulability is the fraction of task sets that met the simulation’s deadline criterion for the tested settings and release pattern.
