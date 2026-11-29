"""
Heavy-only workload generation (Experiment 1: FIFO vs LPP).

[PAPER] Dinh et al., Section 7: RandFixedSum is kept, its range is bounded
to [1.25, sqrt(m)] so every generated task is heavy (U_i > 1) and therefore
requires a dedicated federated cluster.
"""

from __future__ import annotations

import numpy as np
import pytest

from allocation import (
    ExecutionMode,
    PlatformState,
    evaluate_task_on_all_servers,
    select_candidate,
)
from config import Config
from generation import generate_taskset
from generation.random_split import randfixedsum
from model import group_by_server


def heavy_config(**changes) -> Config:
    base = dict(
        seed=1,
        num_cores=16,
        u_norm=0.75,
        num_tasks=6,
        heavy_only=True,
    )
    base.update(changes)
    return Config(**base)


# =====================================================================
# Bounded RandFixedSum
# =====================================================================

def test_randfixedsum_respects_a_lower_bound():
    rng = np.random.default_rng(0)

    for _ in range(200):
        values = randfixedsum(5, 12.0, rng, high=4.0, low=1.25)

        assert values.sum() == pytest.approx(12.0)
        assert values.min() >= 1.25 - 1e-9
        assert values.max() <= 4.0 + 1e-9


def test_randfixedsum_lower_bound_is_exact_at_the_limit():
    """total == n * low leaves no surplus: every value equals low."""

    rng = np.random.default_rng(0)
    values = randfixedsum(4, 5.0, rng, high=3.0, low=1.25)

    assert values == pytest.approx([1.25] * 4)


def test_randfixedsum_rejects_an_impossible_lower_bound():
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError, match="at least"):
        randfixedsum(5, 3.0, rng, high=4.0, low=1.25)


def test_randfixedsum_without_low_is_unchanged():
    """The mixed generator must behave exactly as before."""

    a = randfixedsum(6, 4.0, np.random.default_rng(3))
    b = randfixedsum(6, 4.0, np.random.default_rng(3), low=0.0)

    assert a == pytest.approx(b)


# =====================================================================
# Heavy task sets
# =====================================================================

@pytest.mark.parametrize("seed", [1, 7, 11, 42, 99])
def test_every_generated_task_is_heavy(seed):
    ts = generate_taskset(heavy_config(seed=seed))

    for task in ts.tasks:
        assert task.utilization > 1.0


@pytest.mark.parametrize("seed", [1, 7, 11, 42, 99])
def test_heavy_utilizations_stay_within_the_configured_bounds(seed):
    cfg = heavy_config(seed=seed)
    ts = generate_taskset(cfg)

    for task in ts.tasks:
        assert task.utilization >= cfg.heavy_u_min - 1e-9
        assert task.utilization <= cfg.effective_heavy_u_max + 1e-9


@pytest.mark.parametrize("seed", [1, 7, 11, 42, 99])
def test_heavy_total_utilization_still_matches_the_target(seed):
    cfg = heavy_config(seed=seed)
    ts = generate_taskset(cfg)

    assert ts.total_utilization == pytest.approx(
        cfg.total_utilization
    )


def test_default_upper_bound_is_sqrt_m():
    """[PAPER] Dinh's u_max = sqrt(m)."""

    assert heavy_config(num_cores=16).effective_heavy_u_max == 4.0
    assert heavy_config(num_cores=32).effective_heavy_u_max == pytest.approx(
        32 ** 0.5
    )
    assert heavy_config(
        num_cores=16, heavy_u_max=2.5
    ).effective_heavy_u_max == 2.5


# =====================================================================
# The capacity constraint on heavy task counts
# =====================================================================

def test_max_heavy_tasks_follows_the_load_budget():
    """n_max = U_sum / u_min = m * U_norm / u_min."""

    assert heavy_config(
        num_cores=8, u_norm=0.5
    ).max_heavy_tasks == 3           # 4.0 / 1.25
    assert heavy_config(
        num_cores=16, u_norm=0.75
    ).max_heavy_tasks == 9           # 12.0 / 1.25
    assert heavy_config(
        num_cores=32, u_norm=1.0
    ).max_heavy_tasks == 25          # 32.0 / 1.25


def test_too_many_heavy_tasks_is_rejected_with_guidance():
    cfg = heavy_config(num_cores=8, u_norm=0.5, num_tasks=6)

    with pytest.raises(ValueError, match="only supports 3 tasks"):
        generate_taskset(cfg)


def test_upper_bound_too_low_for_the_total_is_rejected():
    cfg = heavy_config(
        num_cores=16, u_norm=0.75, num_tasks=4, heavy_u_max=2.0
    )

    with pytest.raises(ValueError, match="caps the total"):
        generate_taskset(cfg)


def test_heavy_u_min_must_exceed_one():
    cfg = heavy_config(heavy_u_min=1.0)

    with pytest.raises(ValueError, match="heavy_u_min must be > 1"):
        generate_taskset(cfg)


# =====================================================================
# Critical-path ratio control
# =====================================================================

def test_theta_range_is_enforced_when_set():
    cfg = heavy_config(
        seed=5,
        heavy_theta_range=(0.1, 0.5),
        generation_attempts=400,
    )
    ts = generate_taskset(cfg)

    for task in ts.tasks:
        theta = task.critical_path_length / task.deadline
        assert 0.1 <= theta <= 0.5


def test_theta_is_uncontrolled_by_default():
    """Default is None: whatever the DAG produces is accepted."""

    cfg = heavy_config(seed=1)
    assert cfg.heavy_theta_range is None

    ts = generate_taskset(cfg)
    thetas = [
        task.critical_path_length / task.deadline
        for task in ts.tasks
    ]

    # Seed 1 happens to produce a spread wider than Dinh's [0.125, 0.25].
    assert max(thetas) > 0.25


def test_impossible_theta_range_fails_with_guidance():
    cfg = heavy_config(
        heavy_theta_range=(0.001, 0.002),
        generation_attempts=5,
    )

    with pytest.raises(ValueError, match="Widen heavy_theta_range"):
        generate_taskset(cfg)


def test_theta_range_is_validated():
    with pytest.raises(ValueError, match="0 < low <= high < 1"):
        Config(heavy_theta_range=(0.5, 1.5)).check()


# =====================================================================
# The point of the exercise: federated share
# =====================================================================

@pytest.mark.parametrize("seed", [1, 3, 7, 11, 42])
def test_heavy_workload_makes_every_task_federated_locally(seed):
    """
    The whole reason for this generator: on the local machine every task
    must need a dedicated cluster, so FIFO vs LPP is actually exercised.

    theta control is REQUIRED here, not cosmetic - see the test below.
    """

    cfg = heavy_config(
        seed=seed,
        num_edge_servers=0,
        heavy_u_max=2.0,
        heavy_theta_range=(0.25, 0.5),
        generation_attempts=500,
    )
    ts = generate_taskset(cfg)
    servers = group_by_server(ts.cores)

    for task in ts.tasks:
        candidate = select_candidate(
            evaluate_task_on_all_servers(
                task, servers, PlatformState()
            )
        )

        assert candidate is not None, (
            f"T{task.id} infeasible: theta="
            f"{task.critical_path_length / task.deadline:.3f}"
        )
        assert candidate.execution_mode is ExecutionMode.FEDERATED
        assert candidate.num_processors >= 2


def test_uncontrolled_theta_produces_absurd_core_requirements():
    """
    Documents WHY theta control matters for Experiment 1.

    Heavy-only generation alone is not enough. Because
    m_i = ceil((C - L)/(D - L)) diverges as L -> D, an unconstrained draw
    can demand far more processors than any server owns. Seed 3 produces a
    task with theta = 0.963 needing 71 cores on a 16-core machine.

    Such a task is unschedulable for reasons that have nothing to do with
    the locking protocol, so leaving it in would pollute the FIFO-vs-LPP
    comparison with noise.
    """

    from allocation import required_cores

    cfg = heavy_config(seed=3, num_edge_servers=0)
    ts = generate_taskset(cfg)

    demands = [
        required_cores(
            task.wcet, task.critical_path_length, task.deadline
        )
        for task in ts.tasks
    ]

    assert max(demands) > cfg.num_cores

    # With theta control the same seed stays within the platform.
    controlled = generate_taskset(
        heavy_config(
            seed=3,
            num_edge_servers=0,
            heavy_u_max=2.0,
            heavy_theta_range=(0.25, 0.5),
            generation_attempts=500,
        )
    )

    assert all(
        required_cores(
            task.wcet, task.critical_path_length, task.deadline
        ) <= cfg.num_cores
        for task in controlled.tasks
    )


def test_mixed_workload_is_unchanged_by_default():
    """heavy_only defaults to False; Experiment 2 keeps the old generator."""

    assert Config().heavy_only is False

    ts = generate_taskset(Config(seed=1))

    assert ts.total_utilization == pytest.approx(4.0)
    assert any(task.utilization < 1.0 for task in ts.tasks)


# =====================================================================
# Resource pipeline is untouched by the workload mode
# =====================================================================

@pytest.mark.parametrize("seed", [1, 7, 11])
def test_heavy_tasks_keep_the_wcet_invariant(seed):
    ts = generate_taskset(heavy_config(seed=seed))

    for task in ts.tasks:
        for node in task.real_nodes():
            assert sum(
                segment.length for segment in node.segments
            ) == pytest.approx(node.wcet, abs=1e-9)


@pytest.mark.parametrize("seed", [1, 7, 11])
def test_heavy_tasks_still_receive_resources(seed):
    ts = generate_taskset(heavy_config(seed=seed))

    assert ts.total_critical_sections > 0
    assert ts.resources
