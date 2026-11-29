# Adaptive Request-Level Locking Protocol

When a real-time task needs a resource that is already locked, it can keep a core busy while it waits or suspend and free the core for other work. ARLP makes that choice for each blocked request using the current lock state. This Python simulator accompanies my BSc thesis at the University of Tehran on real-time DAG tasks and whole-task edge offloading.

- [Read the case study](docs/case-study.md) for the design process, published baselines, and results from the submitted thesis.
- [Follow the implementation](docs/implementation.md) from workload generation to the locking decision.
- [Run experiments and interpret the outputs](docs/experiments.md).
- [Research poster (PDF, Persian)](docs/thesis-poster.pdf) — a visual overview of the problem, the ARLP decision rule, and the main results.
- [BSc thesis (PDF, Persian)](docs/thesis-report.pdf) — the full methodology, experiments, and references.

## Run the simulator

Use Python 3.12 from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiment.py --sets 3 --output results/run_smoke
```

The runner writes the settings, per-seed records, and a summary for FIFO, LPP, the global selector, and ARLP. The [recorded smoke run](results/verified_smoke/) shows what those files look like.

[Research archive](archive/README.md)
