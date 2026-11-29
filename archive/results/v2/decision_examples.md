# Adaptive V2 - individual decisions

[PROJECT - EXPERIMENTAL] Real decisions logged during one run (seed 7, 80 requests per resource, critical-section share 0.1, alpha = 1.0).

The frozen rule is

    estimated_wait = holder_remaining + queue_depth * mean_cs_length
    spin_cost      = estimated_wait
    suspend_cost   = alpha * own_cs * (1 + queue_depth)
    SPIN if spin_cost < suspend_cost else SUSPEND

Every row below reproduces its own decision; the script asserts this before writing the table.

| Resource | alpha | Queue depth | Holder remaining | Mean CS | Own CS | Estimated wait | Spin cost | Suspend cost | Decision |
|---|---|---|---|---|---|---|---|---|---|
| R2 | 1.0 | 0 | 1.44 | 9.03 | 0.62 | 1.44 | 1.44 | 0.62 | **SUSPEND** |
| R2 | 1.0 | 0 | 0.43 | 9.03 | 1.44 | 0.43 | 0.43 | 1.44 | **SPIN** |
| R2 | 1.0 | 0 | 2.28 | 9.03 | 3.62 | 2.28 | 2.28 | 3.62 | **SPIN** |
| R1 | 1.0 | 1 | 72.74 | 12.98 | 3.68 | 85.72 | 85.72 | 7.36 | **SUSPEND** |
| R1 | 1.0 | 6 | 15.97 | 12.98 | 34.90 | 93.83 | 93.83 | 244.30 | **SPIN** |
| R1 | 1.0 | 6 | 11.60 | 12.98 | 0.36 | 89.45 | 89.45 | 2.50 | **SUSPEND** |
| R2 | 1.0 | 0 | 3.26 | 9.03 | 3.38 | 3.26 | 3.26 | 3.38 | **SPIN** |
| R2 | 1.0 | 0 | 19.90 | 9.03 | 3.84 | 19.90 | 19.90 | 3.84 | **SUSPEND** |
| R2 | 1.0 | 2 | 18.38 | 9.03 | 0.14 | 36.43 | 36.43 | 0.42 | **SUSPEND** |
| R2 | 1.0 | 0 | 4.08 | 9.03 | 7.25 | 4.08 | 4.08 | 7.25 | **SPIN** |
