# How the simulator works

## Generate the workload and place each task

Each task is a directed acyclic graph (DAG). Its vertices describe pieces of work, and its edges tell the simulator which pieces must finish before others can start. Total work is the sum across vertices. The critical path is the longest chain of dependent work.

The [generator](../generation/generator.py) builds the task sets and assigns resource requests. It splits vertex work into ordinary segments and critical sections. A vertex must acquire the relevant resource before it can execute a critical section.

The [allocator](../allocation/allocator.py) chooses where each whole DAG will execute before the run. An offloaded task stays on one edge server. For each offloaded job, the model charges a fixed delay Δ = γ × CCR × C, where C is total task work, CCR is the communication-to-computation ratio, and γ scales the delay. The delay postpones the root vertices and leaves the deadline in place. The allocator therefore checks which candidates can fit within the remaining execution budget, D − Δ. The simulation checks deadline outcomes after execution and resource blocking.

## Decide how a blocked request waits

The [simulator](../simulation/simulator.py) releases jobs periodically, schedules ready vertices, and processes lock requests and releases. A request can take a free lock immediately. When the lock is busy, the chosen protocol controls how the request waits.

| Policy | How it handles blocked requests |
|---|---|
| FIFO spin | Waits in first-in, first-out order while occupying a core. |
| Limited Pending Protocol (LPP) | Suspends blocked requests. The B limit applies per task and resource, counting requests in the shared pending queue and the current holder. Requests outside that limit stay in the task’s suspension queue. |
| Global selector (V1) | Uses one overhead threshold to select LPP or FIFO before the run. |
| ARLP | Compares spin and suspension scores during the run for each blocked request. Its resource queue keeps requests in FIFO order and records their waiting mode. |

The [case study](case-study.md) explains how H2LP inspired the request-level idea and how LPP informed the suspension model. The [policy code](../simulation/adaptive.py) also retains an earlier queue-depth prototype.

### The scores ARLP compares

| Input | Meaning |
|---|---|
| H | Remaining critical-section work of the current holder |
| N | Number of requests ahead of the new request |
| M | Mean critical-section length for this resource in the generated workload |
| L | Critical-section length of the new request |
| α | Dimensionless suspension-overhead coefficient |

The spin score is **H + N × M**, an estimate of work ahead in the queue. The suspension score is **α × L × (1 + N)**. The runtime charges α × L inside the critical section after suspension. The factor 1 + N is a heuristic used in the score to account for contention. Both scores use work at unit processor speed. ARLP spins when the spin score is strictly lower, and suspends otherwise.

Suppose the holder has two units of work left, one request is ahead, and the mean length is three units. The spin score is five. If the new request needs four units and α is 0.5, the suspension score is four, so ARLP chooses suspension. If α rises to 1, the same request instead chooses spinning. The simulator can subsequently force a spinner to suspend, so it tracks that event separately from the initial choice.

![ARLP decision flowchart from thesis Figure 3-1](figures/arlp-decision.png)
