# EXPERIMENTAL / NOT PART OF THE FINAL THESIS

Exploratory scripts kept for reproducibility of the Adaptive V2 study.
None of these produce a final thesis figure.

The final adaptive policy is **Adaptive V1** (`AlphaOnlyPolicy`):

    alpha <= 0.8  ->  LPP  / SUSPEND
    alpha >  0.8  ->  FIFO / SPIN

The final figures are produced by `../thesis_figures.py`.

| script | what it was for |
|---|---|
| `adaptive_v1_experiment.py` | alpha sweep of a single adaptive version against FIFO/LPP; superseded by `thesis_figures.py` Figure 4 |
| `adaptive_v1_v2_compare.py` | four-arm V1-vs-V2 study that showed V2's queue-depth term is inert for alpha < 1 and harmful above it |

`adaptive_v1_v2_compare.py` constructs `CostBasedPolicy` (V2) **explicitly**
by overriding `Simulator.adaptive_policy` after construction. The shipped
runtime never does this - it always builds `AlphaOnlyPolicy`.
