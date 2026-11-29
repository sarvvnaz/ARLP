"""
Resource pipeline invariants (section G).

Critical-section decomposition PARTITIONS a vertex's existing WCET into
normal and critical sections. It must never add work:

    normal + critical = original WCET

This matches the resource models in Dinh et al. and Jiang et al., where
critical-section execution is part of a task's WCET rather than extra work
appended afterwards. If it were violated, C and L would silently drift
between generation and analysis, and every later blocking bound would be
computed against a different DAG than the one that runs.
"""

from __future__ import annotations

import pytest

from allocation.candidate import (
    PlatformState,
    evaluate_task_on_all_servers,
    select_candidate,
)
from allocation.offload import AggregateCcrOffload
from config import Config
from generation import generate_taskset
from generation.resources import build_node_body
from model import group_by_server

import numpy as np


SEEDS = [1, 7, 11, 42]


def taskset(seed: int):
    return generate_taskset(Config(seed=seed))


# =====================================================================
# 1-3: decomposition preserves WCET, C and L
# =====================================================================

@pytest.mark.parametrize("seed", SEEDS)
def test_decomposition_preserves_vertex_wcet(seed):
    for task in taskset(seed).tasks:
        for node in task.real_nodes():

            assert sum(
                segment.length
                for segment in node.segments
            ) == pytest.approx(node.wcet, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_decomposition_preserves_task_c(seed):
    for task in taskset(seed).tasks:

        from_segments = sum(
            segment.length
            for node in task.real_nodes()
            for segment in node.segments
        )

        assert from_segments == pytest.approx(task.wcet, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_decomposition_preserves_critical_path_l(seed):
    """
    L is a function of vertex WCETs only. Re-running the decomposition with
    a different RNG must not move it.
    """

    ts = taskset(seed)

    before = {
        task.id: task.critical_path_length
        for task in ts.tasks
    }

    rng = np.random.default_rng(seed + 1000)

    for task in ts.tasks:
        for node in task.real_nodes():
            build_node_body(
                node,
                node.resources_used,
                csp=0.9,          # 90% critical
                rng=rng,
            )

    for task in ts.tasks:
        assert task.critical_path_length == pytest.approx(
            before[task.id], abs=1e-9
        )


@pytest.mark.parametrize(
    "csp, expected_critical",
    [
        (0.1, 10.0),
        (0.25, 25.0),
        (0.5, 50.0),
        (0.9, 90.0),
        (1.0, 100.0),
    ],
)
def test_decomposition_splits_rather_than_adds(csp, expected_critical):
    """
    [PROJECT] csp is a FRACTION of the vertex WCET: 0.1 = 10%, 1.0 = 100%.
    Whatever the split, normal + critical must equal the original WCET.
    """

    from model import Node

    node = Node(id=1, wcet=100.0)
    rng = np.random.default_rng(0)

    build_node_body(node, [1, 2, 3], csp=csp, rng=rng)

    critical = sum(
        segment.length
        for segment in node.segments
        if segment.is_critical
    )
    normal = sum(
        segment.length
        for segment in node.segments
        if not segment.is_critical
    )

    assert critical == pytest.approx(expected_critical)
    assert normal == pytest.approx(100.0 - expected_critical)
    assert normal + critical == pytest.approx(100.0)


def test_csp_one_is_degenerate_but_valid():
    """
    csp = 1.0 means the vertex is entirely critical sections. The
    normal sections still exist structurally but have zero length, and no
    segment may be negative.
    """

    from model import Node

    node = Node(id=1, wcet=100.0)
    build_node_body(node, [1, 2], csp=1.0, rng=np.random.default_rng(0))

    normal = [s for s in node.segments if not s.is_critical]

    assert all(segment.length >= 0 for segment in node.segments)
    assert sum(segment.length for segment in normal) == pytest.approx(0.0)
    assert sum(s.length for s in node.segments) == pytest.approx(100.0)


def test_sections_alternate_normal_critical_normal():
    """[PROJECT] v = {c_1, c'_1, ..., c'_{s-1}, c_s}: non-nested, and both
    ends are normal sections."""

    from model import Node

    node = Node(id=1, wcet=100.0)
    build_node_body(node, [1, 2], csp=0.5, rng=np.random.default_rng(0))

    flags = [segment.is_critical for segment in node.segments]

    assert flags == [False, True, False, True, False]


# =====================================================================
# Resources exist before mapping
# =====================================================================

@pytest.mark.parametrize("seed", SEEDS)
def test_resources_are_present_before_any_allocation(seed):
    ts = taskset(seed)

    assert ts.resources
    assert ts.total_critical_sections > 0

    for task in ts.tasks:
        for node in task.real_nodes():
            assert node.segments

    # ...and no vertex has been assigned to a core yet.
    assert all(
        node.core_id is None
        for task in ts.tasks
        for node in task.nodes.values()
    )


# =====================================================================
# 22-23: resources must not steer the mapping
# =====================================================================

@pytest.mark.parametrize("seed", SEEDS)
def test_resource_metadata_does_not_change_candidate_evaluation(seed):
    """
    The strongest form of "resources are metadata at this checkpoint":
    stripping every critical section must leave the mapping bit-identical.

    If any resource-contention term ever leaked into the allocator - an RC
    penalty, a predicted-blocking term - this test would fail.
    """

    def evaluate(strip: bool):
        ts = taskset(seed)

        if strip:
            from model import Segment

            for task in ts.tasks:
                for node in task.real_nodes():
                    node.segments = [Segment(node.wcet)]

        servers = group_by_server(ts.cores)
        offload = AggregateCcrOffload(ccr=0.5)

        return [
            (
                task.id,
                None
                if candidate is None
                else (
                    candidate.server_id,
                    candidate.execution_mode,
                    candidate.core_ids,
                    round(candidate.predicted_end_to_end_bound, 9),
                ),
            )
            for task in ts.tasks
            for candidate in [
                select_candidate(
                    evaluate_task_on_all_servers(
                        task, servers, PlatformState(), offload=offload
                    )
                )
            ]
        ]

    with_resources = evaluate(strip=False)

    # Sanity: the unstripped run really does carry critical sections.
    assert taskset(seed).total_critical_sections > 0

    assert with_resources == evaluate(strip=True)


def test_tasks_sharing_a_resource_are_not_forced_onto_one_server():
    """
    Nothing in the allocator co-locates tasks by resource. Co-location may
    still happen for ordinary capacity reasons - here it is prevented by
    reserving the fast edge servers, so the sharing tasks must split.

    The cost of not co-locating is that a cross-server logical resource is
    NOT covered by the formal LPP/Dinh locking theory; that is flagged in
    diagnostics, not repaired by the mapper.
    """

    from allocation.homogeneous import utilization
    from allocation.offload import NoOffloadCost
    from model import Segment
    from tests.helpers import cores as make_cores, parallel_task

    # One local core, one edge core, same speed.
    servers = group_by_server(
        make_cores([1.0], server_id=None, first_id=0)
        + make_cores([1.0], server_id=1, first_id=1)
    )

    # Two tasks that BOTH access R1, each using 90% of a core.
    tasks = []
    for task_id in (1, 2):
        task = parallel_task([45.0, 45.0], period=100.0, task_id=task_id)
        for node in task.real_nodes():
            node.segments = [
                Segment(40.0),
                Segment(5.0, resource_id=1),
            ]
        tasks.append(task)

    assert all(task.resources_used == [1] for task in tasks)

    state = PlatformState()
    chosen = {}

    for task in tasks:
        candidate = select_candidate(
            evaluate_task_on_all_servers(
                task, servers, state, offload=NoOffloadCost()
            )
        )

        assert candidate is not None
        chosen[task.id] = candidate.server_id

        core = next(
            c
            for server in servers
            for c in server.cores
            if c.id == candidate.core_ids[0]
        )
        state.add_sequential(task.id, core.id, utilization(task, core))

    # Two tasks at U = 0.9 cannot share one core, so the second is pushed to
    # the other server despite both accessing R1.
    assert chosen == {1: None, 2: 1}


@pytest.mark.parametrize("seed", SEEDS)
def test_candidate_evaluation_is_reproducible_for_a_seed(seed):
    def run():
        ts = taskset(seed)
        servers = group_by_server(ts.cores)
        offload = AggregateCcrOffload(ccr=0.5)

        return [
            (
                task.id,
                (
                    None
                    if candidate is None
                    else (
                        candidate.server_id,
                        candidate.execution_mode,
                        candidate.core_ids,
                    )
                ),
            )
            for task in ts.tasks
            for candidate in [
                select_candidate(
                    evaluate_task_on_all_servers(
                        task, servers, PlatformState(), offload=offload
                    )
                )
            ]
        ]

    assert run() == run()
