# Final thesis figure captions

**Figure 1. Federated schedulability under increasing normalized load.**
Normalized utilization $U_{norm}$ is swept over 0.35-0.75 on a local-only
platform of $m=16$ identical processors running $n=4$ heavy DAG tasks
($U_i>1$, $U_i\in[1.25,3.0]$, $\theta=L/D\in[0.25,0.6]$, CSP $=0.1$); no
locking protocol is active. 100 task sets per point, seeds 1-100. Error
bars are 95% Wilson score intervals. (a) Allocation feasibility (the
mapper's analytical acceptance) and observed schedulability (zero deadline
misses in simulation), both over all generated task sets; the two coincide
at every point, so runtime execution agrees exactly with allocation
acceptance. (b) Mean dedicated processors requested per task against the
platform capacity $m=16$. (c) Mean $R/D$ over completed jobs, plotted only
where accepted task sets exist. Schedulability collapses between
$U_{norm}=0.525$ and $0.65$ as per-task processor demand grows.

**Figure 2. Schedulability under increasing resource contention.**
Total requests per resource $N_q$ is swept over {10,30,50,80,150} with
$m=16$, $n=4$ heavy tasks, $U_{norm}=0.5$, $n_r=4$ resources, CSP $=0.15$
and suspension overhead $\alpha=1.0$. 100 task sets per point, seeds
1-100; both protocols receive the same task sets and the same lock-free
allocation plan. Error bars are 95% Wilson score intervals. FIFO spin
degrades gently (100%-83%) while LPP suspension falls to 31%, because each
suspension inflates the critical section to $(1+\alpha)L$ and lengthens
blocking for every request queued behind it. At $\alpha=1$ Adaptive V1
selects FIFO and therefore coincides exactly with the FIFO curve; it is
not drawn separately.

**Figure 3. Schedulability under increasing critical-section demand.**
CSP, the fraction of each vertex's WCET executed inside critical sections,
is swept over 0.05-0.30 with $m=16$, $n=4$ heavy tasks, $U_{norm}=0.5$,
$n_r=4$, 80 requests per resource and $\alpha=1.0$. 100 task sets per
point, seeds 1-100; identical task sets and identical allocation plan for
both protocols. Error bars are 95% Wilson score intervals. Longer
lock-holding times favour spinning throughout: LPP reaches 0% by CSP
$=0.25$ while FIFO still schedules 30%. At $\alpha=1$ Adaptive V1 selects
FIFO and therefore coincides exactly with the FIFO curve; it is not drawn
separately.

**Figure 4. Adaptive V1 sensitivity to suspension overhead.**
The suspension overhead ratio $\alpha$ is swept over 0.0-1.6 in steps of
0.1 with $m=16$, $n=4$ heavy tasks, $U_{norm}=0.5$, $n_r=4$, 80 requests
per resource and CSP $=0.15$. 100 task sets per point, seeds 1-100; all
three arms receive the same task sets and the same lock-free allocation
plan. Error bars in (a) are 95% Wilson score intervals. Adaptive V1 is an
overhead-aware static protocol selector: it chooses LPP for
$\alpha\le0.8$ and FIFO above, as panel (b) shows; it is not queue-depth
aware and does not adapt per request. The 0.8 threshold (dotted line) is
paper-informed, taken from Jiang et al.'s overhead sensitivity; it is not
a universal theorem and is not fitted to this workload. For this workload
FIFO becomes empirically preferable between $\alpha=0.5$ and $0.6$, while
V1 continues to select LPP through $\alpha=0.8$ (shaded band), sacrificing
schedulability there; above the threshold V1 reproduces FIFO exactly.

**Figure 5. Benefit of whole-task edge offloading under increasing load.**
Normalized utilization $U_{norm}$ is swept over 0.4-1.0 on $m=8$ local
processors with a mixed RandFixedSum workload of $n=4$ tasks, CSP $=0.1$
and no locking. The local-only arm has no edge server; the local+edge arm
adds 2 edge servers of 8 processors at 2.0x local speed with offload
factor 0.25. Offloading is whole-task only: an offloaded DAG runs entirely
on one server, so no node-level communication is modelled. 100 task sets
per point, seeds 1-100; both arms receive byte-identical task sets,
verified by hashing the generated workload. Error bars in (a) are 95%
Wilson score intervals. (b) and (c) are two independent partitions of the
same tasks in the local+edge arm - placement and execution mode - and are
shown separately so they are not read as one four-way split. (d) plots
mean $R/D$ over completed jobs; no local-only task set was accepted beyond
$U_{norm}=0.7$, so that series terminates there. Edge access sustains
90-100% schedulability where local-only falls to 0%.

**Figure 6. Sensitivity to edge processor speed.**
Edge processor speed relative to local is swept over {1.0, 1.25, 1.5,
1.75, 2.0, 3.0} at fixed $U_{norm}=0.8$, with $m=8$ local processors, 2
edge servers of 8 processors, $n=4$ tasks, offload factor 0.25, CSP $=0.1$
and no locking. $U_{norm}=0.8$ is used rather than 0.5 because at 0.5 this
sweep is saturated at 100% for every speed above 1.0. 100 task sets per
point, seeds 1-100; the task sets are byte-identical at every speed, so
only the platform changes. Error bars in (a) are 95% Wilson score
intervals. The speed range is a project sensitivity range for our
related-platform specialization of the heterogeneous processor model and
is not sourced from Voudouris et al. Faster edge processors raise
schedulability from 24% to 100%, raise the offloaded share from 13% to
89%, and lower mean $R/D$ monotonically.

