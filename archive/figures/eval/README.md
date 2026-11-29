# Evaluation figure set

Measurement and plotting only — no scheduling or synchronization mechanism was
modified. `simulation/` and `thesis_figures.py` are byte-identical to the
frozen implementation; 408 tests pass. Outputs live in `figures/eval/` and
`results/eval/`; `results/v2/` and `figures/v2/` are untouched provenance.

Every figure ships a `.png`, `.pdf`, `_caption.txt` and a `_config.json`
recording its data source, fixed parameters, swept variable and metric.

## Baselines

| | Configuration |
|---|---|
| **A** federated load | m=16, n=4 heavy DAG tasks, CSP=0.1, no edge, no locking |
| **B** synchronization | m=16, n=4 heavy, U_norm=0.5, n_r=4, CSP=0.10, 80 requests/resource, no edge |
| **C** platform | 8 local cores, 2 edge servers × 8 cores, edge speed 2.0, offload factor 0.25, n=4 mixed, CSP=0.1 |

100 task sets per point, seeds 1–100, identical task sets / resource
decomposition / lock-free allocation plan across protocols.

## Metric vocabulary — never mixed

* **allocation feasibility** — the mapper found a feasible placement.
* **observed schedulability** — simulated task sets with zero deadline misses.
* Analytical schedulability from blocking tests is not reported.
  Adaptive V1 and V2 have no published blocking theorem; their results are
  empirical only.

## Main set

| Figure | Sweep | Metric | Thesis? |
|---|---|---|---|
| `A1_federated_load` | U_norm | allocation feasibility | **Figure 1** |
| `A2_edge_offloading` | U_norm, Local vs Local+Edge | allocation feasibility | **Figure 2** |
| `A3_edge_speed` | edge speed | allocation feasibility | appendix |
| `S1_contention` | requests/resource @ CSP=0.10 | observed schedulability | superseded by S1b |
| `S1b_contention_csp020` | requests/resource @ CSP=0.20 | observed schedulability | **Figure 3** |
| `S2_alpha_schedulability` | alpha | observed schedulability | **Figure 4(a)** |
| `S3_adaptive_decisions` | alpha | policy spin ratio | **Figure 4(b)** |
| `S5_policy_vs_effective` | alpha | policy vs effective spin | appendix |
| `S6_critical_section` | CSP | observed schedulability | **Figure 5** (limitation) |

## Appendix / debug

| Figure | Purpose |
|---|---|
| `S4_decision_examples.md` | ten real logged decisions; every one reproducible from its own row |
| `S7_depth_vs_decision` | spin probability against the queue depth actually observed at the decision |
| `S8_contention_vs_spin` | spin ratio against contention, one curve per alpha |
| `G1_resource_count` | sensitivity to n_r; justifies fixing n_r = 4 |

## Known constraints, recorded rather than worked around

1. **S1 saturates.** At CSP = 0.10 every protocol stays above 95% across the
   whole contention sweep, so it cannot discriminate. S1b repeats it at
   CSP = 0.20 where the system is actually loaded. Both are kept.
2. **The task-count and core-count sweeps are not generatable.** Holding
   `heavy_only`, `n = 4` and `U_norm = 0.5` pins `m · U_norm` inside
   `n · [1.25, 3.0]`. Only `n ∈ {4, 6}` and `m = 16` produce feasible task
   sets; `n = 8` needs U_Σ ≥ 10 against 8 available, and `m = 32` needs
   U_Σ = 16 against a maximum of 12. Sweeping `m` requires either scaling `n`
   with `m` or dropping `heavy_only`. This is a property of the workload
   model, not a defect.
3. **Runtime transfer delay is not modelled** (`offload_delay` is unused in
   `simulation/`), so all edge figures report allocation feasibility and no
   runtime response-time metric is used for the edge arm.
4. **Adaptive V1 coincides with a parent by construction** — LPP at
   alpha ≤ 0.8, FIFO above it. Overlapping curves are its defining behaviour,
   not an anomaly.
5. **Mixed-criticality, OC-HEFT and MSRP are deliberately out of scope** for
   this project and are not evaluated.
