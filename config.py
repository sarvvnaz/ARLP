"""All settings of the system, in one place.

These are generator defaults. The final runner passes explicit experiment
settings; historical scripts have their own baselines.

  * a value  -> change it directly, or use ``set_...``
  * a rule   -> override a ``pick_...`` method
"""

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Config:
    """One experiment setting."""

    seed: int = 1                     # same seed -> same task set

    # platform: the local machine
    num_cores: int = 8                # m, the spec uses 2, 4, 8, 16 or 32
    local_speed: float = 1.0          # all local cores run at the same speed

    # platform: the edge servers (0 servers = no offloading at all)
    num_edge_servers: int = 2         # es, the spec uses 1, 2, 3 or 4
    cores_per_edge_server: int = 8    # the spec uses 8, 16, 32 or 64
    edge_speeds: tuple[float, ...] = (
    1.5,
    2.0,
    2.5,
    3.0,
    )          # edge cores are faster than local ones

    # communication between nodes of the same task (CCR)
    ccr: float = 0.5                  # spec: 0.25 .. 1.75
    comm_factors: tuple = (0.5, 1.5)  # comm = U(0.5 * average, 1.5 * average)

    # load
    u_norm: float = 0.5               # utilization per core, 0.1 .. 1

    # ---------------------------------------------------------------
    # WORKLOAD MODE
    #
    # False (default) -> MIXED workload. Task utilizations come from
    #   RandFixedSum over [0, U_sum]. This is the original project
    #   generator and drives Experiment 2 (offloading behaviour), where
    #   both sequential and federated tasks are wanted.
    #
    # True -> HEAVY-ONLY workload for Experiment 1 (FIFO vs LPP protocol
    #   comparison). Every task satisfies U_i = C_i / D_i > 1, so every task
    #   requires a dedicated federated cluster and actually experiences
    #   resource contention.
    #
    # [PAPER] Dinh et al., Section 7 keep RandFixedSum and simply bound the
    # range: "tasks were generated with utilizations in the range
    # [1.25, sqrt(m)] ... We used Stafford's RandFixedSum algorithm ... the
    # generated utilizations are sampled uniformly in the range [1.25,
    # sqrt(m)], and they sum to the chosen total utilization U."
    # H2LP does the same for its mixed experiment with [a, b] = [0, 2].
    heavy_only: bool = False

    # [PAPER] Dinh's lower bound. Must exceed 1 for the task to be heavy.
    heavy_u_min: float = 1.25

    # [PAPER] Dinh's upper bound is sqrt(m). None means "use sqrt(m)".
    heavy_u_max: float | None = None

    # [PROJECT] Optional control of the critical-path ratio theta = L / D.
    #
    # None (default) -> uncontrolled, whatever the DAG happens to produce.
    #
    # Why this exists: the federated core requirement is
    # m_i = ceil((C - L)/(D - L)), which diverges as L -> D. A task with
    # L/D = 0.75 can demand more processors than any server owns and is
    # then infeasible everywhere, contributing noise rather than signal.
    # [PAPER] Dinh constrains L/T to {0.125 .. 0.25}; H2LP constrains
    # theta in [0.25, 0.5]. Set e.g. (0.125, 0.25) to follow Dinh.
    # Rejected draws are retried up to generation_attempts times.
    heavy_theta_range: tuple[float, float] | None = None

    # [PROJECT] Reject any generated task whose federated core requirement
    # m = ceil((C-L)/(D-L)) exceeds this limit. None disables the check.
    # Set it to the number of processors that will actually be available
    # (usually num_cores) to keep cluster sizes practical and avoid
    # pathological tasks that are unschedulable for reasons unrelated to
    # the protocol being studied.
    heavy_core_limit: int | None = None

    # tasks
    num_tasks: int = 4              # n
    nodes_per_task: tuple = (20, 50)  # |V_i|
    edge_prob: float = 0.1            # p of the Erdos-Renyi graph
    periods: tuple = (2000, 4000, 6000)   # T_i is picked from this list

    # Task-level offloading cost, used by the whole-task Local/Edge layer.
    #
    # [INTEGRATION ASSUMPTION] The project specification only defines a
    # per-EDGE communication cost, and states it applies solely when two
    # vertices sit on two different servers. Under whole-task offloading all
    # vertices of a DAG share one server, so by that rule the internal
    # communication of an offloaded DAG is exactly zero and the spec gives
    # no task-level transfer cost at all.
    #
    # offload_factor scales the aggregate budget CCR * C_i, charged ONCE per
    # offloaded DAG. Set to 0.0 to make offloading free. See
    # allocation/offload.py. This is a project assumption, not a result from
    # Voudouris, Dinh or Jiang, and is meant to be swept.
    offload_factor: float = 1.0

    # OC-HEFT cost weights: Cost = w1 * Exec + w2 * Comm + w3 * RC
    #
    # The spec gives the formula but fixes no values, so they are settings.
    # The three terms are on very different scales -- Comm is driven by
    # CCR * C_i and is usually far larger than Exec -- so these weights are
    # what balances them.
    cost_weights: tuple = (1.0, 1.0, 1.0)   # w1, w2, w3

    # how many times to redraw a task whose critical path does not fit in
    # its deadline before giving up on the setting entirely
    generation_attempts: int = 20

    # federated scheduling: heavy tasks (u > 1) get their own dedicated
    # cluster of cores, light tasks share what is left. Turning this off
    # lets every task use every core, which is plain partitioning.
    federated: bool = True


    # Cost of one context switch, paid twice whenever a request suspends,
    # so it is charged when a node suspends and resumes.
    # MSRP spins and never pays it.
    #
    # ASSUMPTION: no source gives a value. The project definition asks the
    # suspension case to account for the overhead but does not say how
    # much, and neither paper measures it. This is a simulation parameter
    # in the same time unit as the periods, not an empirical figure, so it
    # should be swept rather than trusted -- at 1.0 it is about 0.2% of
    # total blocking, which is small enough not to decide anything.
    context_switch: float = 1.0

    # [PROJECT] Adaptive protocol: the cost of leaving and re-entering a
    # processor. A blocked vertex spins when
    #
    #     waiting_tasks * critical_section <= context_switch + resume
    #
    # and suspends otherwise. These are simulation parameters in the same
    # time unit as the periods, not measured figures, so they should be
    # swept. See simulation/adaptive.py.
    adaptive_context_switch: float = 1.0
    adaptive_resume: float | None = None      # None -> same as the switch

    # shared resources
    num_resources: int = 4            # n_r, the spec allows 2 .. 8
    accesses_per_resource: int = 30   # N_q, the spec uses 10/30/50/80/150
    # [PROJECT] CSP is a FRACTION of a node's execution time that sits
    # inside critical sections:
    #
    #     csp = 0.1  ->  10% critical, 90% normal
    #     csp = 0.5  ->  50% critical, 50% normal
    #     csp = 1.0  -> 100% critical, 0% normal (degenerate; the node is
    #                   entirely critical sections and normal sections have
    #                   zero length)
    #
    # The specification writes CSP = [0.1, 1]. An earlier reading treated
    # that as PERCENTAGE POINTS (0.1% .. 1%), which made critical work about
    # 0.06%-0.6% of C - far too small for blocking to matter, and it would
    # have flattened any FIFO-vs-LPP comparison before it started.
    #
    # Note that CSP does NOT change C, L or U: decomposition only partitions
    # a vertex's existing WCET. It changes how much of that WCET is held
    # under a lock, which is what the protocol comparison is about.
    csp: float = 0.5                  # fraction of a node spent in critical sections

    # ---------------------------------------------------------------
    @property
    def total_utilization(self) -> float:
        """U = m * U_norm.

        Only the local cores count here: U_norm is defined as the load of
        the local machine. The edge servers are extra capacity that the
        mapping step may use, not part of this formula.
        """
        return self.num_cores * self.u_norm

    @property
    def effective_heavy_u_max(self) -> float:
        """[PAPER] Dinh's upper bound sqrt(m), unless overridden."""

        if self.heavy_u_max is not None:
            return self.heavy_u_max

        return float(np.sqrt(self.num_cores))

    @property
    def max_heavy_tasks(self) -> int:
        """
        How many heavy tasks the load budget allows:

            n_max = U_sum / u_min = m * U_norm / u_min

        Heavy tasks are expensive. At m=8, U_norm=0.5, u_min=1.25 this is
        3 - which is why Dinh evaluates at m in {12, 24, 36} rather than at
        small core counts.
        """

        return int(
            self.total_utilization
            // self.heavy_u_min
        )

    @property
    def num_edge_cores(self) -> int:
        return self.num_edge_servers * self.cores_per_edge_server

    @property
    def total_cores(self) -> int:
        """Local cores plus every edge core."""
        return self.num_cores + self.num_edge_cores

    @property
    def offloading_enabled(self) -> bool:
        """False when there are no edge servers (the local-only scenario)."""
        return self.num_edge_servers > 0

    # -- setters: change a value ------------------------------------
    def set_num_cores(self, m):
        self.num_cores = m
        return self

    def set_num_edge_servers(self, es):
        self.num_edge_servers = es
        return self

    def set_cores_per_edge_server(self, m):
        self.cores_per_edge_server = m
        return self

    def set_edge_speeds(self, speeds):
        self.edge_speeds = tuple(speeds)
        return self

    def set_ccr(self, ccr):
        self.ccr = ccr
        return self

    def set_u_norm(self, u):
        self.u_norm = u
        return self

    def set_num_tasks(self, n):
        self.num_tasks = n
        return self

    def set_nodes_per_task(self, low, high):
        self.nodes_per_task = (low, high)
        return self

    def set_periods(self, periods):
        self.periods = tuple(periods)
        return self

    def set_num_resources(self, n_r):
        self.num_resources = n_r
        return self

    def set_accesses_per_resource(self, n_q):
        self.accesses_per_resource = n_q
        return self

    def set_csp(self, csp):
        self.csp = csp
        return self

    def copy_with(self, **changes):
        """A copy with some values changed (used for parameter sweeps)."""
        return replace(self, **changes)

    # -- pickers: change a rule -------------------------------------
    def pick_period(self, rng: np.random.Generator) -> float:
        """T_i. Override this to use a formula instead of a list."""
        return float(rng.choice(self.periods))

    def pick_num_nodes(self, rng: np.random.Generator) -> int:
        """|V_i|, not counting the source and the sink."""
        low, high = self.nodes_per_task
        return int(rng.integers(low, high + 1))

    def pick_comm_cost(self, average: float, rng: np.random.Generator) -> float:
        """Cost of one edge: uniform between 0.5 and 1.5 of the average."""
        low, high = self.comm_factors
        return float(rng.uniform(low * average, high * average))

    # ---------------------------------------------------------------
    def check(self) -> None:
        if self.num_cores < 1:
            raise ValueError("num_cores must be >= 1")
        if not 0.1 <= self.u_norm <= 1.0:
            raise ValueError("u_norm must be between 0.1 and 1")
        if self.num_tasks < 1:
            raise ValueError("num_tasks must be >= 1")
        if not 0.1 <= self.csp <= 1.0:
            raise ValueError(
                "csp must be between 0.1 and 1 "
                "(fraction of a node spent in critical sections)"
            )
        if self.num_edge_servers < 0:
            raise ValueError("num_edge_servers must be >= 0")
        if self.local_speed <= 0:
            raise ValueError("core speeds must be > 0")
        if self.ccr <= 0:
            raise ValueError("ccr must be > 0")
        if self.offload_factor < 0:
            raise ValueError("offload_factor must be >= 0")

        if self.heavy_only:

            if self.heavy_u_min <= 1.0:
                raise ValueError(
                    "heavy_u_min must be > 1 for a heavy-only workload "
                    "(a task is heavy iff U_i = C_i / D_i > 1)"
                )

            if self.effective_heavy_u_max < self.heavy_u_min:
                raise ValueError(
                    f"heavy_u_max ({self.effective_heavy_u_max:.3f}) must "
                    f"be >= heavy_u_min ({self.heavy_u_min})"
                )

            if self.num_tasks > self.max_heavy_tasks:
                raise ValueError(
                    f"cannot generate {self.num_tasks} heavy tasks: "
                    f"U_sum = m * U_norm = {self.total_utilization:.3f} "
                    f"only supports {self.max_heavy_tasks} tasks at "
                    f"u_min = {self.heavy_u_min}. Raise num_cores or "
                    f"u_norm, or lower num_tasks."
                )

            if self.num_tasks * self.effective_heavy_u_max < (
                self.total_utilization - 1e-9
            ):
                raise ValueError(
                    f"cannot generate {self.num_tasks} heavy tasks summing "
                    f"to {self.total_utilization:.3f}: the upper bound "
                    f"u_max = {self.effective_heavy_u_max:.3f} caps the "
                    f"total at {self.num_tasks * self.effective_heavy_u_max:.3f}"
                )

        if self.heavy_theta_range is not None:

            low, high = self.heavy_theta_range

            if not 0.0 < low <= high < 1.0:
                raise ValueError(
                    "heavy_theta_range must satisfy 0 < low <= high < 1 "
                    "(theta = L / D, and L >= D is never schedulable)"
                )
        if len(self.cost_weights) != 3:
            raise ValueError("cost_weights must be (w1, w2, w3)")
        if any(w < 0 for w in self.cost_weights):
            raise ValueError("cost weights must be >= 0")
        if any(speed <= 0 for speed in self.edge_speeds):
            raise ValueError(
                "all Edge speeds must be > 0"
            )

    def describe(self) -> str:
        if self.offloading_enabled:
            platform = (f"m={self.num_cores} local + {self.num_edge_servers} edge"
                        f"x{self.cores_per_edge_server} "
                        f"(speed {self.local_speed}/"
                        f"{'|'.join(str(s) for s in self.edge_speeds)})")
        else:
            platform = f"m={self.num_cores} local only (no offloading)"
        return (f"{platform}, U_norm={self.u_norm}, "
                f"U={self.total_utilization:.2f}, n={self.num_tasks} tasks, "
                f"n_r={self.num_resources}, CSP={self.csp:.0%}, CCR={self.ccr}, "
                f"seed={self.seed}")
