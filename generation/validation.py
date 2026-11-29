from __future__ import annotations

from math import isclose

import networkx as nx

from config import Config
from model import TaskSet, taskset


ABS_TOL = 1e-6


def validate_generated_taskset(
    taskset: TaskSet,
    cfg: Config,
) -> None:
    """
    Validate generation-specific contracts.

    These checks depend on Config, so they do not belong in the generic
    static model classes.
    """

    _validate_platform(
        taskset,
        cfg,
    )

    _validate_total_utilization(
        taskset,
        cfg,
    )

    _validate_tasks(
        taskset,
        cfg,
    )

    _validate_resources(
        taskset,
        cfg,
    )


# =====================================================================
# Platform
# =====================================================================

def _validate_platform(
    taskset: TaskSet,
    cfg: Config,
) -> None:

    expected_local = cfg.num_cores

    expected_edge = (
        cfg.num_edge_servers
        * cfg.cores_per_edge_server
    )

    if len(taskset.local_cores) != expected_local:
        raise ValueError(
            "wrong number of Local cores"
        )

    if len(taskset.edge_cores) != expected_edge:
        raise ValueError(
            "wrong number of Edge cores"
        )

    if any(
        not isclose(
            core.speed,
            cfg.local_speed,
            abs_tol=ABS_TOL,
        )
        for core in taskset.local_cores
    ):
        raise ValueError(
            "Local core speed does not match Config"
        )

    for core in taskset.edge_cores:

        if not any(
            isclose(
                core.speed,
                allowed,
                abs_tol=ABS_TOL,
            )
            for allowed in cfg.edge_speeds
        ):
            raise ValueError(
                f"Edge core {core.id} has invalid "
                f"speed {core.speed}"
            )

# =====================================================================
# Utilization
# =====================================================================

def _validate_total_utilization(
    taskset: TaskSet,
    cfg: Config,
) -> None:
    """
    Project definition:

        U = m * U_norm

    where m is the number of Local cores.
    """

    expected = cfg.total_utilization

    actual = taskset.total_utilization

    if not isclose(
        actual,
        expected,
        rel_tol=0.0,
        abs_tol=ABS_TOL,
    ):
        raise ValueError(
            f"total utilization mismatch: "
            f"expected {expected}, got {actual}"
        )


# =====================================================================
# Tasks and DAGs
# =====================================================================

def _validate_tasks(
    taskset: TaskSet,
    cfg: Config,
) -> None:

    if len(taskset.tasks) != cfg.num_tasks:
        raise ValueError(
            "wrong number of generated tasks"
        )

    valid_periods = set(
        float(period)
        for period in cfg.periods
    )

    for task in taskset.tasks:

        # ---------------------------------------------------------
        # Period / deadline
        # ---------------------------------------------------------

        if task.period not in valid_periods:
            raise ValueError(
                f"task {task.id}: invalid period {task.period}"
            )

        if not isclose(
            task.deadline,
            task.period,
            abs_tol=ABS_TOL,
        ):
            raise ValueError(
                f"task {task.id}: D must equal T"
            )

        # ---------------------------------------------------------
        # DAG
        # ---------------------------------------------------------

        if not nx.is_directed_acyclic_graph(
            task.graph
        ):
            raise ValueError(
                f"task {task.id}: graph contains a cycle"
            )

        roots = [
            node_id
            for node_id in task.graph
            if task.graph.in_degree(node_id) == 0
        ]

        leaves = [
            node_id
            for node_id in task.graph
            if task.graph.out_degree(node_id) == 0
        ]

        if roots != [task.source_id]:
            raise ValueError(
                f"task {task.id}: graph must have one source"
            )

        if leaves != [task.sink_id]:
            raise ValueError(
                f"task {task.id}: graph must have one sink"
            )

        # ---------------------------------------------------------
        # Number of real nodes
        # ---------------------------------------------------------

        low, high = cfg.nodes_per_task

        if not (
            low
            <= task.num_nodes
            <= high
        ):
            raise ValueError(
                f"task {task.id}: node count out of range"
            )

        # Real nodes + source + sink.
        if task.num_graph_nodes != task.num_nodes + 2:
            raise ValueError(
                f"task {task.id}: expected source and sink"
            )

        # ---------------------------------------------------------
        # Source / sink
        # ---------------------------------------------------------

        source = task.nodes[
            task.source_id
        ]

        sink = task.nodes[
            task.sink_id
        ]

        if not source.is_dummy:
            raise ValueError(
                f"task {task.id}: source must be dummy"
            )

        if not sink.is_dummy:
            raise ValueError(
                f"task {task.id}: sink must be dummy"
            )

        if not isclose(
            source.wcet,
            0.0,
            abs_tol=ABS_TOL,
        ):
            raise ValueError(
                f"task {task.id}: source WCET must be zero"
            )

        if not isclose(
            sink.wcet,
            0.0,
            abs_tol=ABS_TOL,
        ):
            raise ValueError(
                f"task {task.id}: sink WCET must be zero"
            )

        # ---------------------------------------------------------
        # C_i and U_i identities
        # ---------------------------------------------------------

        sum_node_work = sum(
            node.wcet
            for node in task.real_nodes()
        )

        if not isclose(
            task.wcet,
            sum_node_work,
            abs_tol=ABS_TOL,
        ):
            raise ValueError(
                f"task {task.id}: C_i != sum C_v"
            )

        expected_u = (
            task.wcet
            / task.period
        )

        if not isclose(
            task.utilization,
            expected_u,
            abs_tol=ABS_TOL,
        ):
            raise ValueError(
                f"task {task.id}: U_i != C_i/T_i"
            )

        # ---------------------------------------------------------
        # Nodes
        # ---------------------------------------------------------

        for node in task.real_nodes():

            node_u = (
                node.wcet
                / task.period
            )

            if node_u >= 1.0:
                raise ValueError(
                    f"task {task.id}, node {node.id}: "
                    "node utilization must be < 1"
                )

            segment_total = sum(
                segment.length
                for segment in node.segments
            )

            if not isclose(
                segment_total,
                node.wcet,
                abs_tol=ABS_TOL,
            ):
                raise ValueError(
                    f"task {task.id}, node {node.id}: "
                    "segments do not sum to WCET"
                )

            # -----------------------------------------------------
            # CSP
            # -----------------------------------------------------

            if node.num_critical_sections == 0:
                expected_critical = 0.0

            else:
                # [PROJECT] csp is a FRACTION of the vertex WCET
                # (0.1 = 10%, 1.0 = 100%), not percentage points.
                expected_critical = (
                    node.wcet
                    * cfg.csp
                )

            if not isclose(
                node.critical_work,
                expected_critical,
                abs_tol=ABS_TOL,
            ):
                raise ValueError(
                    f"task {task.id}, node {node.id}: "
                    "wrong CSP interpretation"
                )

            # -----------------------------------------------------
            # Non-nested representation
            # -----------------------------------------------------

            for first, second in zip(
                node.segments,
                node.segments[1:],
            ):

                if (
                    first.is_critical
                    and second.is_critical
                ):
                    raise ValueError(
                        f"task {task.id}, node {node.id}: "
                        "adjacent critical sections found"
                    )

        # ---------------------------------------------------------
        # Communication
        # ---------------------------------------------------------

        for u, v in task.graph.edges:

            cost = task.comm_cost(
                u,
                v,
            )

            if cost < 0:
                raise ValueError(
                    f"task {task.id}: negative communication cost"
                )

            # Our rebuilt model uses zero communication on dummy edges.
            if (
                task.nodes[u].is_dummy
                or task.nodes[v].is_dummy
            ):

                if not isclose(
                    cost,
                    0.0,
                    abs_tol=ABS_TOL,
                ):
                    raise ValueError(
                        f"task {task.id}: dummy edge must have zero comm"
                    )


# =====================================================================
# Resources
# =====================================================================

def _validate_resources(
    taskset: TaskSet,
    cfg: Config,
) -> None:

    if len(taskset.resources) != cfg.num_resources:
        raise ValueError(
            "wrong number of shared resources"
        )

    for resource in taskset.resources:

        actual = (
            taskset.resource_access_count(
                resource.id
            )
        )

        if actual != cfg.accesses_per_resource:
            raise ValueError(
                f"R{resource.id}: expected "
                f"{cfg.accesses_per_resource} accesses, "
                f"found {actual}"
            )