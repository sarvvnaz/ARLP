import math

from config import Config
from generation.generator import generate_taskset


def small_config(**changes):
    """
    Small, fast configuration for unit tests.
    """

    cfg = Config(
        seed=1,

        # Local platform
        num_cores=2,
        local_speed=1.0,

        # Workload
        u_norm=0.5,
        num_tasks=2,
        nodes_per_task=(5, 5),
        periods=(100,),

        # DAG / communication
        edge_prob=0.1,
        ccr=0.25,

        # Resources
        num_resources=2,
        accesses_per_resource=2,
        csp=0.5,

        # Edge platform
        num_edge_servers=1,
        cores_per_edge_server=4,
        edge_speeds=(1.5, 2.0, 2.5),
    )

    return cfg.copy_with(**changes)


def test_total_utilization():
    """
    U = m * U_norm
    """

    cfg = small_config()

    taskset = generate_taskset(cfg)

    expected = (
        cfg.num_cores
        * cfg.u_norm
    )

    assert math.isclose(
        taskset.total_utilization,
        expected,
        abs_tol=1e-6,
    )


def test_task_and_node_math():
    """
    Check:

        U_i = C_i / T_i
        C_i = sum(C_v)
        U_v < 1
        segments sum to C_v
    """

    taskset = generate_taskset(
        small_config()
    )

    for task in taskset.tasks:

        # C_i = sum C_v
        expected_work = sum(
            node.wcet
            for node in task.real_nodes()
        )

        assert math.isclose(
            task.wcet,
            expected_work,
            abs_tol=1e-6,
        )

        # U_i = C_i / T_i
        assert math.isclose(
            task.utilization,
            task.wcet / task.period,
            abs_tol=1e-6,
        )

        for node in task.real_nodes():

            # U_v < 1
            assert (
                node.wcet / task.period
                < 1.0
            )

            # segments reconstruct the node WCET
            segment_work = sum(
                segment.length
                for segment in node.segments
            )

            assert math.isclose(
                segment_work,
                node.wcet,
                abs_tol=1e-6,
            )


def test_node_counts():
    """
    nodes_per_task=(5,5) means:

        5 real computational nodes
        + source
        + sink
        = 7 graph nodes
    """

    taskset = generate_taskset(
        small_config()
    )

    for task in taskset.tasks:

        assert task.num_nodes == 5

        assert (
            task.num_graph_nodes
            == 7
        )


def test_csp():
    """
    CSP is in percentage points.

        0.5 -> 0.5%

    Therefore:

        critical_work =
            WCET * 0.5 / 100
    """

    cfg = small_config(
        csp=0.5
    )

    taskset = generate_taskset(cfg)

    for task in taskset.tasks:

        for node in task.real_nodes():

            if node.num_critical_sections == 0:

                assert math.isclose(
                    node.critical_work,
                    0.0,
                    abs_tol=1e-6,
                )

                continue

            # [PROJECT] csp is a FRACTION of the vertex WCET
            # (0.1 = 10%, 1.0 = 100%), not percentage points.
            expected = (
                node.wcet
                * cfg.csp
            )

            assert math.isclose(
                node.critical_work,
                expected,
                abs_tol=1e-6,
            )


def test_resource_accesses():
    """
    Every resource must appear exactly
    accesses_per_resource times in the generated
    critical sections.
    """

    cfg = small_config()

    taskset = generate_taskset(cfg)

    for resource in taskset.resources:

        actual = (
            taskset.resource_access_count(
                resource.id
            )
        )

        assert (
            actual
            == cfg.accesses_per_resource
        )


def test_no_adjacent_critical_sections():
    """
    Node structure must remain:

        NS -> CS -> NS -> CS -> NS

    not:

        CS -> CS
    """

    taskset = generate_taskset(
        small_config()
    )

    for task in taskset.tasks:

        for node in task.real_nodes():

            for first, second in zip(
                node.segments,
                node.segments[1:],
            ):

                assert not (
                    first.is_critical
                    and second.is_critical
                )


def test_dummy_edges_have_zero_communication():
    """
    Synthetic source/sink edges do not represent
    real processor-to-processor communication.
    """

    taskset = generate_taskset(
        small_config()
    )

    for task in taskset.tasks:

        for u, v in task.graph.edges:

            if (
                task.nodes[u].is_dummy
                or task.nodes[v].is_dummy
            ):

                assert math.isclose(
                    task.comm_cost(u, v),
                    0.0,
                    abs_tol=1e-9,
                )


def test_real_edge_communication_range():
    """
    For real -> real edges:

        average = CCR * C_i

        comm in [
            0.5 * average,
            1.5 * average
        ]
    """

    cfg = small_config(
        ccr=0.25
    )

    taskset = generate_taskset(cfg)

    for task in taskset.tasks:

        average = (
            cfg.ccr
            * task.wcet
        )

        low = (
            cfg.comm_factors[0]
            * average
        )

        high = (
            cfg.comm_factors[1]
            * average
        )

        for u, v in task.graph.edges:

            if (
                task.nodes[u].is_dummy
                or task.nodes[v].is_dummy
            ):
                continue

            comm = task.comm_cost(
                u,
                v,
            )

            assert (
                low
                <= comm
                <= high
            )


def test_platform():
    """
    Local cores stay at speed 1.

    Edge core speed must be selected from
    Config.edge_speeds.
    """

    cfg = small_config()

    taskset = generate_taskset(cfg)

    assert (
        len(taskset.local_cores)
        == cfg.num_cores
    )

    expected_edge_count = (
        cfg.num_edge_servers
        * cfg.cores_per_edge_server
    )

    assert (
        len(taskset.edge_cores)
        == expected_edge_count
    )

    assert all(
        math.isclose(
            core.speed,
            cfg.local_speed,
        )
        for core in taskset.local_cores
    )

    assert all(
        core.speed in cfg.edge_speeds
        for core in taskset.edge_cores
    )


def test_same_seed_reproduces_edge_speeds():
    """
    The same seed must reproduce the same
    randomly selected Edge speeds.
    """

    cfg = small_config(
        seed=42
    )

    first = generate_taskset(cfg)
    second = generate_taskset(cfg)

    first_speeds = [
        core.speed
        for core in first.edge_cores
    ]

    second_speeds = [
        core.speed
        for core in second.edge_cores
    ]

    assert (
        first_speeds
        == second_speeds
    )