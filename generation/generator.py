from __future__ import annotations

import math
from typing import List

import numpy as np

from config import Config
from model import Core, Node, Task, TaskSet

from .communication import assign_communication_costs
from .dag import SOURCE_ID, generate_dag
from .random_split import randfixedsum, uunifast
from .resources import generate_resources
from .validation import validate_generated_taskset


NODE_UTIL_LIMIT = 1.0 - 1e-9


def generate_taskset(cfg: Config) -> TaskSet:
    """
    Generate one complete static workload + platform.

    This function does NOT perform:
        - heavy/light classification
        - federated allocation
        - OC-HEFT mapping
        - schedulability testing
        - runtime simulation
    """

    cfg.check()

    rng = np.random.default_rng(cfg.seed)

    # ------------------------------------------------------------
    # 1. Platform
    # ------------------------------------------------------------
    cores = _generate_cores(
        cfg,
        rng,
        )

    # ------------------------------------------------------------
    # 2. Number of REAL nodes in each DAG
    # ------------------------------------------------------------
    node_counts = [
        cfg.pick_num_nodes(rng)
        for _ in range(cfg.num_tasks)
    ]

    # ------------------------------------------------------------
    # 3. Split total utilization over tasks
    # ------------------------------------------------------------
    task_utils = _generate_task_utilizations(
        cfg,
        node_counts,
        rng,
    )

    # ------------------------------------------------------------
    # 4 + 5. DAG topology, periods, node utilizations, WCETs
    # ------------------------------------------------------------
    tasks = [
        _generate_task(
            task_id=task_id,
            utilization=float(utilization),
            num_nodes=num_nodes,
            cfg=cfg,
            rng=rng,
        )
        for task_id, (utilization, num_nodes)
        in enumerate(
            zip(task_utils, node_counts),
            start=1,
        )
    ]

    # ------------------------------------------------------------
    # 6 + 7. Shared resources + node bodies
    # ------------------------------------------------------------
    resources = generate_resources(
        tasks,
        cfg,
        rng,
    )

    taskset = TaskSet(
        tasks=tasks,
        resources=resources,
        cores=cores,
    )

    validate_generated_taskset(
        taskset,
        cfg,
    )

    return taskset


def generate_many(
    cfg: Config,
    count: int = 100,
) -> List[TaskSet]:
    """
    Generate deterministic task sets using consecutive seeds.
    """

    if count < 1:
        raise ValueError("count must be >= 1")

    return [
        generate_taskset(
            cfg.copy_with(
                seed=cfg.seed + index
            )
        )
        for index in range(count)
    ]


# =====================================================================
# Platform
# =====================================================================

def _generate_cores(
    cfg: Config,
    rng: np.random.Generator,

) -> List[Core]:
    """
    Build Local cores first, followed by Edge cores.

    Local:
        speed = cfg.local_speed
        server_id = None

    Edge:
        speed = ONE value picked from cfg.edge_speeds PER SERVER
        server_id = 1, 2, ...

    [PROJECT] Each server is internally HOMOGENEOUS: every core of a server
    shares that server's speed. The platform is heterogeneous BETWEEN
    execution domains, not within one.

    An earlier version drew a speed independently for every edge core, which
    made each server an internally unrelated multiprocessor. That is a
    harder processor-selection problem than this project studies, and
    nothing in the specification asks for it - the specification describes a
    server by a single processor speed. Per-core speed variation would be
    artificial heterogeneity invented to justify per-core ranking.
    """

    cores: List[Core] = []

    # Local machine
    for core_id in range(cfg.num_cores):

        cores.append(
            Core(
                id=core_id,
                speed=cfg.local_speed,
                server_id=None,
            )
        )

    next_core_id = cfg.num_cores

    # Edge servers
    for server_id in range(
        1,
        cfg.num_edge_servers + 1,
    ):

        # One draw per server, not per core.
        speed = float(
            rng.choice(
                cfg.edge_speeds
            )
        )

        for _ in range(
            cfg.cores_per_edge_server
        ):

            cores.append(
                Core(
                    id=next_core_id,
                    speed=speed,
                    server_id=server_id,
                )
            )

            next_core_id += 1

    return cores


# =====================================================================
# Task utilization
# =====================================================================

def _generate_task_utilizations(
    cfg: Config,
    node_counts: List[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Split

        U = m_local * U_norm

    over cfg.num_tasks tasks.

    A task may have utilization > 1.

    The only structural requirement at this stage is that task i's
    utilization can be split over its own |V_i| real nodes with every
    node utilization strictly below 1.
    """

    total = cfg.total_utilization

    if len(node_counts) != cfg.num_tasks:
        raise ValueError(
            "node_counts must contain one entry per task"
        )

    # ------------------------------------------------------------
    # HEAVY-ONLY workload (Experiment 1: FIFO vs LPP).
    #
    # [PAPER] Dinh et al., Section 7: keep RandFixedSum, bound the range
    # to [1.25, sqrt(m)] so that every task is heavy (U_i > 1) and
    # therefore needs a dedicated federated cluster.
    # ------------------------------------------------------------
    if cfg.heavy_only:

        u_min = cfg.heavy_u_min
        u_max = cfg.effective_heavy_u_max

        task_utils = randfixedsum(
            cfg.num_tasks,
            total,
            rng,
            high=u_max,
            low=u_min,
        )

        # A heavy task needs U_i > 1 and must still be splittable over its
        # own vertices with every vertex utilization below 1.
        for utilization, num_nodes in zip(task_utils, node_counts):

            if utilization <= 1.0:
                raise ValueError(
                    f"heavy generation produced U={utilization:.4f} <= 1"
                )

            if utilization >= num_nodes * NODE_UTIL_LIMIT:
                raise ValueError(
                    f"U={utilization:.4f} cannot be split over "
                    f"{num_nodes} vertices"
                )

        return task_utils

    # Each task i has capacity approximately |V_i|,
    # because every node must satisfy U_v < 1.
    total_capacity = sum(
        count * NODE_UTIL_LIMIT
        for count in node_counts
    )

    if total >= total_capacity:
        raise ValueError(
            f"U={total:.4f} cannot fit into "
            f"{sum(node_counts)} real nodes"
        )

    # Draw a fixed-total task split, but reject draws where one
    # task exceeds the capacity of its own number of nodes.
    for _ in range(10_000):

        task_utils = randfixedsum(
            cfg.num_tasks,
            total,
            rng,
        )

        valid = all(
            utilization
            < num_nodes * NODE_UTIL_LIMIT
            for utilization, num_nodes
            in zip(task_utils, node_counts)
        )

        if valid:
            return task_utils

    raise ValueError(
        "could not generate a task-utilization split "
        "compatible with the selected DAG sizes"
    )


# =====================================================================
# One task
# =====================================================================

def _generate_task(
    task_id: int,
    utilization: float,
    num_nodes: int,
    cfg: Config,
    rng: np.random.Generator,
) -> Task:
    """
    Generate exactly one periodic DAG task.

    When cfg.heavy_theta_range is set, the DAG is redrawn until its
    critical-path ratio theta = L / D falls inside that range; see
    Config.heavy_theta_range for why. Otherwise no filtering is performed.
    """

    theta_range = cfg.heavy_theta_range
    core_limit = cfg.heavy_core_limit

    if theta_range is None and core_limit is None:
        return _draw_task(
            task_id, utilization, num_nodes, cfg, rng
        )

    last: Task | None = None
    last_reason = ""

    for _ in range(max(1, cfg.generation_attempts)):

        last = _draw_task(
            task_id, utilization, num_nodes, cfg, rng
        )

        theta = last.critical_path_length / last.deadline

        if theta_range is not None:
            low, high = theta_range
            if not low <= theta <= high:
                last_reason = (
                    f"theta={theta:.4f} outside [{low}, {high}]"
                )
                continue

        if core_limit is not None:
            # [PROJECT] Reject pathological DAGs: a task whose critical path
            # nearly fills its deadline demands a cluster larger than the
            # machine and is unschedulable for reasons unrelated to the
            # protocol under study.
            needed = _required_cores(last)

            if needed is None or needed > core_limit:
                last_reason = (
                    f"needs {needed} cores > limit {core_limit} "
                    f"(theta={theta:.4f})"
                )
                continue

        return last

    raise ValueError(
        f"task {task_id}: no acceptable DAG within "
        f"{cfg.generation_attempts} attempts ({last_reason}). Widen "
        f"heavy_theta_range, raise heavy_core_limit, or raise "
        f"generation_attempts."
    )


def _required_cores(task: Task) -> int | None:
    """m = ceil((C - L)/(D - L)); None when L >= D."""

    span = task.critical_path_length
    deadline = task.deadline

    if span >= deadline:
        return None

    return max(
        1,
        math.ceil(
            (task.wcet - span)
            / (deadline - span)
        ),
    )


def _draw_task(
    task_id: int,
    utilization: float,
    num_nodes: int,
    cfg: Config,
    rng: np.random.Generator,
) -> Task:
    """One unfiltered draw of a periodic DAG task."""

    graph = generate_dag(
        num_nodes=num_nodes,
        edge_probability=cfg.edge_prob,
        rng=rng,
    )

    sink_id = num_nodes + 1

    period = cfg.pick_period(rng)

    # Split task utilization among the REAL nodes.
    node_utils = uunifast(
        n=num_nodes,
        total=utilization,
        rng=rng,
        limit=NODE_UTIL_LIMIT,
    )

    nodes = {}

    for node_id in graph.nodes:

        is_dummy = node_id in (
            SOURCE_ID,
            sink_id,
        )

        if is_dummy:
            wcet = 0.0

        else:
            node_u = float(
                node_utils[node_id - 1]
            )

            wcet = (
                node_u
                * period
            )

        nodes[node_id] = Node(
            id=node_id,
            wcet=wcet,
            is_dummy=is_dummy,
        )

    task = Task(
        id=task_id,
        period=period,
        graph=graph,
        nodes=nodes,
        source_id=SOURCE_ID,
        sink_id=sink_id,
    )

    assign_communication_costs(
        task,
        cfg,
        rng,
    )

    return task