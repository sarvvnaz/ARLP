# Changes from project(2).zip

## Executable changes

- `allocation/candidate.py`: validate transfer delay; check the sequential
  computation budget; pass D-Delta to homogeneous and optional FTSC sizing.
- `allocation/homogeneous.py`: optional execution-deadline argument; default
  behavior remains unchanged when no delay is passed.
- `allocation/voudouris.py`: the same optional execution budget for FTSC.
- `simulation/simulator.py`: `arlp` alias for V2; validate plan delays; delay
  DAG roots per job without moving release/deadline; explicitly suppress
  internal inter-server communication for whole-task plans.
- `run_experiment.py`: one explicit final entry point that actually passes
  the configured offload model to allocation and reports denominator choices.

No changes to the ARLP cost comparison, FIFO ordering, LPP B-limit,
suspension-overhead formula, EDF dispatch, forced demotion, or task generator.
The old V1 default is retained to avoid changing historical calls silently.

## Organization

Historical scripts, generated reports, results and figures are under `legacy/`.
Their relative layout is preserved there. Cache files and macOS metadata are
excluded from the delivered ZIP. The original uploaded ZIP remains untouched.
Historical source modules used by tests/imports stay in their original packages.
README is authoritative; old comments and papers' attributions in legacy code
are not a substitute for checking the underlying publications.

## Existing results

Old edge feasibility and runtime results are not corrected by relabeling them.
They require rerunning and may change. Local-only zero-transfer behavior is
intended to remain unchanged. New sample results are labeled smoke checks,
not a reproduction or replacement of the final poster.
