# Adaptive V2 figures - captions

[PROJECT - EXPERIMENTAL] Adaptive V2 is a heuristic runtime protocol contributed by this project. It has no published blocking analysis and is not paper-proven.

## fig_a1_alpha_policy_spin

**Figure A1. Policy spin ratio against suspension overhead.** RESEARCH QUESTION: does Adaptive V2 adapt differently from Adaptive V1, or does it merely reproduce it? WORKLOAD: 100 heavy-only federated task sets, 16 processors, normalized load 0.5, two shared resources, 80 requests per resource, critical-section share 0.1; identical task sets, seeds and allocation plans for every protocol. SWEPT: the suspension-overhead ratio alpha. WHY IT EXISTS: FIFO always spins and LPP always suspends, so both are horizontal references. Adaptive V1 is a configuration-time selector and can only step between those two references at its threshold alpha = 0.8. Any intermediate value can therefore only be produced by a protocol that decides per request at run time.

## fig_a2_alpha_effective_spin

**Figure A2. Effective spin ratio and forced demotions.** RESEARCH QUESTION: does the adaptation survive the runtime, or is it undone by the correctness mechanism? WORKLOAD: as Figure A1. WHY IT EXISTS: a spinner may be forcibly demoted so that a granted lock holder can obtain a processor, which converts it into a suspender after the decision was taken. The policy spin ratio counts what the rule chose; the effective spin ratio counts what actually remained spinning. The two are reported separately and never combined, and the bars give the number of forced demotions that separates them. Forced demotion is a correctness mechanism, not an adaptive decision.

## fig_b_decision_regions

**Figure B. Decision boundary of the frozen rule.** RESEARCH QUESTION: why does Adaptive V2 behave the way the measured figures show? This figure contains no simulation output: it is the frozen equation itself, normalized by the resource's mean critical section m, so that SPIN holds exactly when holder_remaining/m + queue_depth is below alpha * (own_cs/m) * (1 + queue_depth). PANEL (a) fixes the request's own critical section at the resource mean and shows that for alpha < 1 the spin region shrinks as the queue deepens, while for alpha > 1 it widens. PANEL (b) shows the same boundary in terms of the request's own length: a request longer than the resource mean leans towards spinning, because the suspension charge it would pay scales with its own critical section. WHY IT EXISTS: it explains, before any performance figure is interpreted, why alpha is the dominant input and queue depth only a secondary modifier - when a request is of average length the critical-section scale cancels from both sides of the comparison.

## fig_c_contention_spin

**Figure C. Contention sensitivity.** RESEARCH QUESTION: does runtime contention influence the decisions at all? WORKLOAD: as Figure A1, with the number of requests per resource swept over 40, 80 and 160 and critical-section share held at 0.1. PANEL (a) gives the policy and effective spin ratios for three values of alpha; PANEL (b) gives the mean queue depth actually observed at the decision point and the number of forced demotions. WHY IT EXISTS: to establish the SIZE of the contention effect rather than its existence. Contention shifts the spin ratio, but alpha selects the level around which it shifts; contention is a secondary modifier, not the dominant factor.

## fig_d_critical_section_sensitivity

**Figure D. Critical-section sensitivity, and the mechanism behind it.** RESEARCH QUESTION: when does runtime adaptation help, and when does the cost of suspension dominate? WORKLOAD: as Figure A1, with the critical-section share swept over 0.1, 0.2 and 0.3. TOP ROW: schedulability against alpha for all four protocols, one panel per critical-section share, with 95% Wilson intervals. BOTTOM ROW: the causal chain for Adaptive V2 at alpha = 1 - how many suspension episodes occur, how much lock-held time they add at alpha*L each, and what that does to deadlines. WHY IT EXISTS: this is the axis on which Adaptive V2's advantage reverses, and the bottom row shows the mechanism rather than only the outcome.

## fig_e_protocol_comparison

**Figure E. Comparison against the fixed baselines.** RESEARCH QUESTION: how does Adaptive V2 compare against fixed spinning and fixed suspension across workload conditions? WORKLOAD: 100 task sets per point, identical across protocols. PANEL (a) sweeps alpha, panel (b) sweeps contention, and panel (c) breaks the waiting time into spinning, suspension and the alpha*L suspension overhead. WHY IT EXISTS: to place the runtime hybrid against its two fixed parents and its configuration-time predecessor under identical conditions. Adaptive V2 may beat both baselines, lie between them, or fall below either; all four outcomes are reported as measured.

