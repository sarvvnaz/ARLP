import networkx as nx

from allocation.classification import (
    classify,
    is_heavy,
    is_light,
)
from allocation.federated import (
    allocate,
    required_cores,
)
from model import Core, Node, Task, TaskSet


def parallel_task(
    task_id: int,
    wcets: list[float],
    deadline: float,
) -> Task:
    """
    Build a simple parallel DAG:

              -> node 1 ->
             /            
        source -> node 2 -> sink
                         /
              -> node 3 ->

    Every real node is directly between source and sink.

    Therefore:

        C = sum(wcets)
        L = max(wcets)

    This makes the expected federated calculations
    easy to verify by hand.
    """

    source_id = 0
    sink_id = len(wcets) + 1

    graph = nx.DiGraph()

    nodes = {
        source_id: Node(
            id=source_id,
            wcet=0.0,
            is_dummy=True,
        ),
        sink_id: Node(
            id=sink_id,
            wcet=0.0,
            is_dummy=True,
        ),
    }

    graph.add_node(source_id)
    graph.add_node(sink_id)

    for node_id, wcet in enumerate(
        wcets,
        start=1,
    ):
        nodes[node_id] = Node(
            id=node_id,
            wcet=float(wcet),
        )

        graph.add_edge(
            source_id,
            node_id,
        )

        graph.add_edge(
            node_id,
            sink_id,
        )

    return Task(
        id=task_id,
        period=float(deadline),
        graph=graph,
        nodes=nodes,
        source_id=source_id,
        sink_id=sink_id,
    )


def make_taskset(
    tasks: list[Task],
    cores: list[Core],
) -> TaskSet:
    """
    Small helper for allocation tests.

    Resources are irrelevant at this stage,
    so the resource list is empty.
    """

    return TaskSet(
        tasks=tasks,
        resources=[],
        cores=cores,
    )


def test_heavy_light_classification():
    """
    Heavy iff:

        U_i = C_i / T_i > 1

    Light iff:

        U_i <= 1
    """

    light = parallel_task(
        task_id=1,
        wcets=[2, 2],
        deadline=10,
    )

    heavy = parallel_task(
        task_id=2,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    # Light:
    #
    # C = 4
    # T = 10
    # U = 0.4

    assert is_light(light)
    assert not is_heavy(light)

    # Heavy:
    #
    # C = 12
    # T = 6
    # U = 2

    assert is_heavy(heavy)
    assert not is_light(heavy)


def test_classify_taskset():
    """
    Check that classify() separates task IDs correctly.
    """

    light = parallel_task(
        task_id=1,
        wcets=[2, 2],
        deadline=10,
    )

    heavy = parallel_task(
        task_id=2,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
        Core(id=2, speed=1.0),
        Core(id=3, speed=1.0),
    ]

    taskset = make_taskset(
        tasks=[light, heavy],
        cores=cores,
    )

    result = classify(taskset)

    assert result.heavy == [2]
    assert result.light == [1]


def test_utilization_exactly_one_is_light():
    """
    Our definition is:

        heavy: U > 1
        light: U <= 1

    Therefore U = 1 is light.
    """

    task = parallel_task(
        task_id=1,
        wcets=[2, 2],
        deadline=4,
    )

    assert task.utilization == 1.0

    assert is_light(task)
    assert not is_heavy(task)


def test_required_cores_unit_speed():
    """
    C = 12
    L = 3
    D = 6

    m = ceil(
            (C - L)
            /
            (D - L)
        )

      = ceil(
            9 / 3
        )

      = 3
    """

    task = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    assert task.wcet == 12
    assert task.critical_path_length == 3

    assert (
        required_cores(
            task,
            speed=1.0,
        )
        == 3
    )


def test_required_cores_faster_speed():
    """
    The same workload on faster identical processors
    should need no more processors than on slow ones.
    """

    task = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    slow = required_cores(
        task,
        speed=1.0,
    )

    fast = required_cores(
        task,
        speed=2.0,
    )

    assert fast <= slow


def test_critical_path_cannot_meet_deadline():
    """
    If:

        L / speed >= D

    then even unlimited parallelism cannot make
    the critical path meet the deadline.

    required_cores() returns 0 to represent this.
    """

    task = parallel_task(
        task_id=1,
        wcets=[10, 1, 1],
        deadline=5,
    )

    # L = 10
    # speed = 1
    #
    # L / speed = 10 >= 5

    assert (
        required_cores(
            task,
            speed=1.0,
        )
        == 0
    )


def test_invalid_speed():
    """
    Processor speed must always be positive.
    """

    task = parallel_task(
        task_id=1,
        wcets=[3, 3, 3],
        deadline=5,
    )

    try:
        required_cores(
            task,
            speed=0.0,
        )

        assert False

    except ValueError:
        pass


def test_heavy_task_gets_dedicated_cluster():
    """
    A heavy task must receive its own dedicated
    federated cluster.
    """

    heavy = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
        Core(id=2, speed=1.0),
        Core(id=3, speed=1.0),
    ]

    taskset = make_taskset(
        tasks=[heavy],
        cores=cores,
    )

    result = allocate(taskset)

    assert result.feasible

    assert heavy.id in result.clusters

    assert (
        len(result.clusters[heavy.id])
        == 3
    )


def test_heavy_clusters_are_disjoint():
    """
    Dedicated clusters of different heavy tasks
    must never share physical cores.
    """

    heavy_1 = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    heavy_2 = parallel_task(
        task_id=2,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    cores = [
        Core(id=i, speed=1.0)
        for i in range(6)
    ]

    taskset = make_taskset(
        tasks=[
            heavy_1,
            heavy_2,
        ],
        cores=cores,
    )

    result = allocate(taskset)

    assert result.feasible

    cluster_1 = set(
        result.clusters[1]
    )

    cluster_2 = set(
        result.clusters[2]
    )

    assert cluster_1.isdisjoint(
        cluster_2
    )


def test_light_tasks_use_shared_cores():
    """
    Light tasks do not receive dedicated federated
    clusters.

    They use the cores remaining after heavy-task
    allocation.
    """

    light = parallel_task(
        task_id=1,
        wcets=[2, 2],
        deadline=10,
    )

    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
    ]

    taskset = make_taskset(
        tasks=[light],
        cores=cores,
    )

    result = allocate(taskset)

    assert result.feasible

    assert light.id not in result.clusters

    assert set(result.shared) == {
        0,
        1,
    }


def test_heavy_and_light_allocation():
    """
    Heavy task receives dedicated processors.

    Whatever remains becomes the shared pool
    for light tasks.
    """

    heavy = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    light = parallel_task(
        task_id=2,
        wcets=[1, 1],
        deadline=10,
    )

    cores = [
        Core(id=i, speed=1.0)
        for i in range(5)
    ]

    taskset = make_taskset(
        tasks=[
            heavy,
            light,
        ],
        cores=cores,
    )

    result = allocate(taskset)

    assert result.feasible

    assert len(
        result.clusters[heavy.id]
    ) == 3

    assert light.id not in result.clusters

    assert len(result.shared) == 2


def test_uniform_speed_cluster():
    """
    A heavy task cluster must contain processors
    having the same speed.

    The allocator must not calculate the requirement
    using one speed and then fill the cluster with
    slower processors.
    """

    heavy = parallel_task(
        task_id=1,
        wcets=[2, 2, 2, 2, 1],
        deadline=4,
    )

    cores = [
        # Only one fast core.
        Core(
            id=0,
            speed=2.0,
            server_id=1,
        ),

        # Four unit-speed cores.
        Core(
            id=1,
            speed=1.0,
        ),
        Core(
            id=2,
            speed=1.0,
        ),
        Core(
            id=3,
            speed=1.0,
        ),
        Core(
            id=4,
            speed=1.0,
        ),
    ]

    taskset = make_taskset(
        tasks=[heavy],
        cores=cores,
    )

    result = allocate(taskset)

    assert result.feasible

    cluster = result.clusters[
        heavy.id
    ]

    speeds = {
        taskset.core(core_id).speed
        for core_id in cluster
    }

    # Every processor in the cluster
    # must have the same speed.
    assert len(speeds) == 1


def test_fastest_valid_speed_class_is_selected():
    """
    If a fast uniform-speed cluster is large enough,
    prefer it over slower speed classes.
    """

    heavy = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    cores = [
        Core(
            id=0,
            speed=2.0,
            server_id=1,
        ),
        Core(
            id=1,
            speed=2.0,
            server_id=1,
        ),
        Core(
            id=2,
            speed=1.0,
        ),
        Core(
            id=3,
            speed=1.0,
        ),
        Core(
            id=4,
            speed=1.0,
        ),
    ]

    taskset = make_taskset(
        tasks=[heavy],
        cores=cores,
    )

    result = allocate(taskset)

    assert result.feasible

    cluster = result.clusters[
        heavy.id
    ]

    speeds = {
        taskset.core(core_id).speed
        for core_id in cluster
    }

    assert speeds == {2.0}


def test_insufficient_capacity_is_infeasible():
    """
    If no uniform-speed class has enough processors,
    federated allocation must fail rather than create
    a mixed-speed cluster.
    """

    heavy = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    # At speed 1 the task requires 3 cores,
    # but only 2 exist.
    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
    ]

    taskset = make_taskset(
        tasks=[heavy],
        cores=cores,
    )

    result = allocate(taskset)

    assert not result.feasible

    assert heavy.id not in result.clusters

    assert result.reason


def test_light_task_needs_shared_core():
    """
    If heavy tasks consume all processors while light
    tasks still exist, the allocation is infeasible.
    """

    heavy = parallel_task(
        task_id=1,
        wcets=[3, 3, 3, 3],
        deadline=6,
    )

    light = parallel_task(
        task_id=2,
        wcets=[1, 1],
        deadline=10,
    )

    # Heavy task needs all 3 unit-speed cores.
    cores = [
        Core(id=0, speed=1.0),
        Core(id=1, speed=1.0),
        Core(id=2, speed=1.0),
    ]

    taskset = make_taskset(
        tasks=[
            heavy,
            light,
        ],
        cores=cores,
    )

    result = allocate(taskset)

    assert not result.feasible
    assert result.shared == []

    assert (
        "light" in result.reason.lower()
        or "shared" in result.reason.lower()
    )