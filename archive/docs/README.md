# ARLP project

Start with `run_experiment.py`. ARLP is the existing ContentionAwarePolicy,
previously named Adaptive V2 / CAHL. Its decision equation has not changed.
`protocol="adaptive"` still defaults to V1 for compatibility; use
`protocol="arlp"` for the final policy.

## Install and run

Python 3.12 is the tested version. From this directory:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiment.py --sets 100 --output results/run_001
```

The runner uses 8 local cores, two 8-core edge servers at speed 2,
4 tasks, 4 resources, U_norm=0.5, 80 requests per resource, CSP=0.10,
alpha=1, CCR=0.5 and gamma=0.25. These are explicit mixed-workload settings,
not a claim that every historical chart used this baseline.

For another point, use a new output directory:

```bash
python run_experiment.py --sets 100 --gamma 0.5 --output results/gamma_050
python run_experiment.py --sets 100 --edge-servers 0 --output results/local_only
python run_experiment.py --sets 100 --alpha 5 --output results/alpha_5
```

`raw.csv` contains per-seed protocol results. `summary.csv` distinguishes
allocation feasibility, overall success out of all generated sets, and
observed schedulability conditional on successful allocation. `config.json`
records the configuration. Existing result directories are not overwritten.
All four protocols receive the same generated taskset and allocation plan.
Generation failures stop the run rather than silently changing the denominator.

## Code map

| Location | Purpose |
| --- | --- |
| `generation/` | DAGs, WCETs, resource requests and segments |
| `model/` | Task, node, core and resource data |
| `allocation/allocator.py` | Server selection and frozen placement |
| `allocation/candidate.py` | Sequential screening and server candidates |
| `allocation/homogeneous.py` | Dedicated cluster sizing |
| `allocation/offload.py` | gamma × CCR × C transfer model |
| `simulation/simulator.py` | Events, execution, lock queues and deadlines |
| `simulation/adaptive.py` | ARLP rule and legacy V1/prototype classes |
| `analysis/` | Separate analytical utilities, not the final runner |
| `tests/` | Original suite plus transfer regression tests |
| `legacy/` | Historical scripts, reports, experiments and result snapshots |

## Corrections and limits

Transfer is now charged once **per released job**, not once for the entire
simulation and not per DAG vertex. It delays the roots by Delta=gamma×CCR×C
without consuming a CPU or shifting the original absolute deadline. This is
a fixed aggregate pre-compute delay, not a packet/bandwidth simulator.

Allocation sizes homogeneous clusters against D-Delta, so transfer can require
more cores. Sequential candidates must satisfy both their utilization check
and isolated computation+transfer <= D. This remains lock-free screening:
shared-core interference and resource blocking are assessed in simulation,
not proven safe by that isolated bound. The optional unrelated FTSC path
also sizes against the remaining execution budget.

Do not cite observed success as a proof for every sporadic arrival sequence.
The simulator releases jobs synchronously and periodically at kT, for one
hyperperiod. Resource ownership is globally abstracted without distributed
lock-message latency. ARLP scores use unit-speed work rather than a
destination-speed-aware waiting prediction. Suspension adds alpha×L to the
critical-section work and therefore lengthens lock holding; these existing
assumptions are unchanged.

Historical files are preserved in `legacy/`, not endorsed as current output.
Their documentation contains superseded names and assumptions. In particular,
edge results must be regenerated after the transfer fix. Historical figure
scripts may read cached CSVs; the supported fresh-data path is the runner above.
To investigate an old script, run with the project root on PYTHONPATH, e.g.
`PYTHONPATH=. python legacy/thesis_figures.py --help` on macOS/Linux.
Old source modules remain where needed to preserve imports and original tests.

See `CHANGES.md` for the exact scope and `VALIDATION.md` for checks performed.
