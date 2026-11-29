# Validation

Tested with Python 3.12 and the versions in requirements.txt.

| Check | Result |
| --- | --- |
| Original uploaded source, full suite | 408 passed, 9 skipped |
| Cleaned source, full suite | 424 passed, 9 skipped |
| New transfer regression cases | 16 passed |
| Compile allocation, generation, model, simulation and runner | Passed |
| Original vs cleaned local-only timeline comparison | Exact match, 3 seeds × 4 protocols |
| Final runner with default edge baseline | Completed, 3 seeds |
| Final runner with local-only baseline | Completed, 3 seeds |
| Final runner with gamma=1 | Completed, 2 seeds |

The exact comparison used 16 local cores, no edge servers, heavy-only work,
U_norm=0.5, CSP=0.1, 80 requests/resource and alpha=1. It compared job completion
times, deadline misses, spin/suspend/overhead totals, and decision counts for
FIFO, LPP, V1 and V2. This is a targeted regression check, not exhaustive proof.

Two old transfer tests were updated because they previously expected an
accepted placement with Delta=D and positive computation. They now use a
feasible transfer budget while still testing that C and L are not inflated.
The new tests separately assert rejection when transfer exhausts the deadline.
No tests were removed or newly skipped to obtain the passing count.

The original nine skipped cases remain skipped. Their historical comments
refer to superseded experiments; passing the suite is not evidence that these
skipped behaviors were validated. The explicit V2 test module is exercised.

Smoke outputs live in results/verified_smoke, results/verified_local_smoke and
results/verified_gamma_smoke. Small samples are for execution checks only.
No 100-seed poster sweep was reproduced, and no old chart was silently updated.
See README for unchanged model limitations and CHANGES for patch scope.
