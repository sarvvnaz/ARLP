# ARLP — Choosing how to wait for a lock

**BSc thesis · University of Tehran · Sarvenaz Salehi · September 2026**  
**Supervisor · Dr. Ahmad Khonsari**

I spent about nine months building and testing a simulator for real-time tasks. My main question was simple: when a task needs a resource that someone else is using, should it keep its core busy while it waits, or give up the core and resume later?

The first option is called **spinning**. It can make sense if the lock is about to be released. The second is **suspension**. It frees the core for other work, but suspending and resuming also has a cost. I wanted to see whether the simulator could make that choice for each request using the information it already had about the lock.

## What I took from earlier work

The idea started when I read Chen and colleagues’ **H2LP** paper. Their protocol uses a token mechanism to control how many requests compete at the global level. Some requests suspend while they wait at the internal stage, while requests admitted to the next stage can spin for the shared lock. Seeing both kinds of waiting in one protocol made me wonder whether I could choose between them based on what was happening at the moment a request got blocked. [Chen et al., 2021 · thesis reference 7](https://doi.org/10.1145/3477017)

I also studied Jiang and colleagues’ **Limited Pending Protocol**, or **LPP**, which I used as my suspension baseline. LPP limits how many requests from one task can compete for the same lock at once. The paper calls that limit **B**. For example, with B = 1, if one part of a task holds the lock, another part of the same task has to wait in its task’s suspension queue. It can move into the shared first-in, first-out pending queue once that task has room under the limit. The holder counts toward B, so one parallel task cannot fill the shared queue with its own requests. [Jiang et al., 2019 · thesis reference 3, §3](https://picture.iczhiku.com/resource/ieee/whKSiUYIDQSUImMb.pdf)

For the spinning baseline, I used **FIFO spin locking**, following the first-in, first-out approach studied by Dinh and colleagues. A blocked request keeps its core busy and waits its turn. FIFO and LPP therefore gave me two established research baselines, one based on spinning and the other on suspension. [Dinh et al., 2018 · thesis reference 2](https://www.cse.wustl.edu/~cdgill/publications/TPDS18_blocking_analysis.pdf)

## Two approaches to making the choice

| Approach | When it decides | What it uses |
|---|---|---|
| **Global selector (V1)** | Before the simulation runs | One suspension-overhead setting. It picks FIFO or LPP once for the whole run. |
| **ARLP** | During the simulation, when a request finds the lock busy | The current holder’s remaining work, the requests already in the queue, and the estimated cost of suspending this request. Requests in the same run can make different choices. |

My first selector gave me a straightforward way to test the overhead trade-off. However, it gave the same answer to a request arriving just before the lock was released and one arriving behind three other requests. To tell those situations apart, I moved the choice into the part of the simulator that handles blocked requests.

I also ran into a problem with my early estimate of context-switch overhead. It made suspension look too expensive, so the simulator chose spinning too often. The LPP paper’s experiments gave me a simpler model to work with. They increased the modeled critical-section cost by a proportion of its length. I used that idea to represent the extra work of suspending and resuming, with α as the overhead coefficient. This gave me a parameter I could vary in the simulator. [Jiang et al., 2019 · §5](https://picture.iczhiku.com/resource/ieee/whKSiUYIDQSUImMb.pdf)

## Why the queue mattered on both sides

The queue was the tricky part because it affected the two choices in different ways. As more requests joined the queue, spinning could tie up a core for longer. At the same time, my simulator adds suspension overhead while the request holds the lock, which can delay other requests. I ended up using the queue length in both estimates.

- **Spin score** = holder’s remaining work + number of requests ahead × average critical-section length for that resource.
- **Suspend score** = α × this request’s critical-section length × (1 + number of requests ahead).

For example, if the holder has two units of work left and one request is ahead with an average length of three units, the spin score is five. If my request needs four units of work under the lock and α is 0.5, the suspend score is four, so ARLP suspends. With the same queue and α set to 1, the suspend score rises to eight, and ARLP spins. A tie goes to suspension.

The queue multiplier is a heuristic for the decision. In the first example, the simulator charges two units of extra work for suspension, even though the score is four. Both scores use work at unit processor speed as a common scale.

![ARLP decision flowchart](figures/arlp-decision.png)

*Thesis Figure 3-1, p. 50. This diagram describes the decision and queue flow. The scoring rule is in `simulation/adaptive.py`, and `simulation/simulator.py` supplies the lock state and tracks what happens after the choice.*

## Where edge servers fit

Each task is a directed acyclic graph, or DAG. Its vertices are pieces of work, and its edges show which pieces must finish first. Before a simulation begins, the allocator decides where each whole graph will execute. It can run locally or on one edge server, and that placement stays fixed throughout the run.

Early on, my mentor suggested OC-HEFT, a HEFT-inspired approach, as a starting point for thinking about communication costs. As I worked through the implementation, I moved toward placing each graph as a whole. That let me represent communication as one transfer delay before an offloaded job could start. In the thesis model, the delay is γ × CCR × C, where C is the graph’s total computation work, CCR is the communication-to-computation ratio, and γ scales the cost of offloading.

I compared the local machine on its own with the same machine plus two edge servers. The local machine had eight cores, and each edge server had eight cores at twice the local processing speed. At a normalized load of 0.60, the thesis reports that the allocator found a placement for **27%** of task sets locally and **100%** with edge servers available. This measures whether the workload could be placed before the locking simulation begins.

![Allocation feasibility with and without edge servers](figures/edge-feasibility.png)

*Thesis Figure 4-2, p. 57. Allocation feasibility across normalized loads of 0.40 to 1.00, with 100 generated task sets per point. The figure comes from the submitted thesis.*

A later correction in the repository charges transfer once for each released offloaded job and leaves the original deadline in place. For example, a job with ten time units until its deadline and two units of transfer delay has eight time units left for execution and waiting. The regression tests in `tests/test_offload_completion.py` check that behavior. The figures here show the submitted thesis results. The corrected runner has separate smoke-run outputs.

## What the comparisons showed

For the locking experiments, I gave FIFO, LPP, the global selector, and ARLP the same generated DAGs and the same allocation for each comparison. I used 100 task sets per point, with seeds 1 through 100. A task set counted as schedulable in the simulation when all its jobs met their deadlines. H2LP inspired the design, while FIFO and LPP were the published locking protocols I ran head to head. The global selector was my own baseline for testing whether it helped to move the choice into runtime.

| Thesis comparison | ARLP | LPP | FIFO | Global selector |
|---|---:|---:|---:|---:|
| **Local only, high suspension overhead** (α = 5, Fig. 4-4) | 97% | 0% | 100% | 100% |
| **Local + edge, heavy request contention** (250 requests per resource, 25% critical-section work, Fig. 4-9) | 98% | 89% | 66% | 66% |
| **Local + edge, longer critical sections** (30% critical-section work, Fig. 4-11) | 89% | 81% | 60% | 60% |

*Approximate observed schedulability reported in Chapter 4. Each row comes from a separate sweep. The offloading result above measures allocation feasibility.*

In the local overhead sweep, FIFO and the global selector had the strongest deadline results at α = 5. In the edge contention sweep, ARLP kept more task sets schedulable than either of them. I also wanted to see whether ARLP was actually using both modes in one run. In the local-plus-edge overhead sweep, the share of initial decisions that chose spinning rose from **0% at α = 0** to **about 49% at α = 5**. A request can start spinning and later be forced to suspend, so I tracked those switches separately in the simulator.

![Initial spin choices as suspension overhead rises](figures/edge-spin-choice.png)

*Thesis Figure 4-8, p. 63. Share of ARLP’s initial choices that selected spinning in the local-plus-edge setup, with 100 generated task sets per overhead setting.*

![Observed schedulability as critical-section work increases](figures/critical-section-sweep.png)

*Thesis Figure 4-11, p. 67. Observed schedulability as the critical-section share increases from 10% to 50% in the local-plus-edge setup, with 100 generated task sets per point.*

## What I learned from building it

The most useful change was moving the decision to the moment when the simulator finally had the information it needed. A setting chosen before the run can tell me how expensive suspension is in general. At runtime, the simulator can also see whether the holder is almost done and how much work is already in line. Keeping the first selector gave me a way to test whether that extra information helped.

The results describe the generated workloads and the simulator’s periodic releases. The model uses a fixed transfer delay and abstracts away network messages for locking. Within that setup, the implementation, decision logs, and tests show how the rule developed and where its choices helped.
