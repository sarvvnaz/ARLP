# S4 — Adaptive V2 individual decision examples

`[PROJECT — EXPERIMENTAL]` Every decision is reproducible from its own row.

Baseline B, seed 3, alpha = 1.0, CSP = 0.10, 4 resources, 80 requests/resource.
This run logged 129 blocked requests: 45 chose SPIN, 84 chose SUSPEND.

The frozen rule, evaluated once per blocked request:

```
estimated_wait = holder_remaining + depth * mean_cs
spin_cost      = estimated_wait
suspend_cost   = alpha * cs * (1 + depth)
SPIN if spin_cost < suspend_cost else SUSPEND
```

| t | R | depth | holder_rem | own cs | mean_cs | spin_cost | suspend_cost | decision |
|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 79.5 | R1 | 0 | 5.24 | 8.05 | 6.61 | **5.24** | **8.05** | SPIN |
| 147.9 | R4 | 0 | 20.82 | 8.64 | 5.98 | **20.82** | **8.64** | SUSPEND |
| 165.8 | R1 | 1 | 13.38 | 5.11 | 6.61 | **19.99** | **10.22** | SUSPEND |
| 173.4 | R1 | 2 | 5.78 | 78.66 | 6.61 | **19.00** | **235.97** | SPIN |
| 511.9 | R1 | 0 | 14.91 | 15.01 | 6.61 | **14.91** | **15.01** | SPIN |
| 884.5 | R3 | 0 | 2.81 | 24.73 | 6.75 | **2.81** | **24.73** | SPIN |
| 1298.6 | R3 | 1 | 42.69 | 3.23 | 6.75 | **49.45** | **6.47** | SUSPEND |
| 2732.7 | R4 | 0 | 40.16 | 6.79 | 5.98 | **40.16** | **6.79** | SUSPEND |
| 2764.8 | R2 | 0 | 5.97 | 8.14 | 5.92 | **5.97** | **8.14** | SPIN |
| 2878.0 | R1 | 3 | 2.79 | 0.62 | 6.61 | **22.62** | **2.48** | SUSPEND |

## How to read two contrasting rows

* A request with a **short own critical section** pays little to suspend (`alpha*cs*(1+depth)` is small) while the wait it would burn is comparatively long, so it suspends.
* A request with a **long own critical section** meeting a **nearly finished holder** has a small `spin_cost` and a large `suspend_cost`, so it spins.

Both rows can occur on the same resource, at the same alpha, inside the same run: that is what per-request adaptation means.
