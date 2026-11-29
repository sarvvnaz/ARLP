from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Dict, List

from model import Core, Task, TaskSet

from .classification import classify


@dataclass
class Allocation:
    """
    Result of federated core allocation.

    clusters:
        heavy task id -> dedicated core ids

    shared:
        cores left for all light tasks
    """

    clusters: Dict[int, List[int]] = field(
        default_factory=dict
    )

    shared: List[int] = field(
        default_factory=list
    )

    heavy: List[int] = field(
        default_factory=list
    )

    light: List[int] = field(
        default_factory=list
    )

    feasible: bool = True
    reason: str = ""

    def cores_for(
        self,
        task: Task,
    ) -> List[int]:

        if task.id in self.clusters:
            return self.clusters[task.id]

        return self.shared


def required_cores(
    task: Task,
    speed: float = 1.0,
) -> int:
    """
    Dedicated processors required for a heavy DAG task
    on a uniform-speed cluster.

        C' = C / speed
        L' = L / speed

        m_i = ceil(
            (C' - L')
            /
            (D - L')
        )

    Returns 0 if even the critical path alone cannot
    fit before the deadline at this speed.
    """

    if speed <= 0:
        raise ValueError(
            "speed must be > 0"
        )

    C = task.wcet / speed
    L = task.critical_path_length / speed
    D = task.deadline

    if L >= D:
        return 0

    value = (
        (C - L)
        /
        (D - L)
    )

    return max(
        1,
        math.ceil(value),
    )


def allocate(
    taskset: TaskSet,
) -> Allocation:
    """
    Federated allocation.

    Heavy tasks:
        receive exclusive uniform-speed clusters.

    Light tasks:
        share every core that remains.

    Faster speed classes are considered first.
    """

    classification = classify(
        taskset
    )

    result = Allocation(
        heavy=list(classification.heavy),
        light=list(classification.light),
    )

    heavy_tasks = [
        taskset.task(task_id)
        for task_id in classification.heavy
    ]

    free = list(
        taskset.cores
    )

    # Give harder/heavier tasks first chance.
    heavy_tasks.sort(
        key=lambda task: task.utilization,
        reverse=True,
    )

    for task in heavy_tasks:

        candidate = _choose_cluster(
            task,
            free,
        )

        if candidate is None:

            result.feasible = False

            result.reason = (
                f"no uniform-speed cluster can "
                f"support heavy task {task.id}"
            )

            return result

        result.clusters[
            task.id
        ] = [
            core.id
            for core in candidate
        ]

        taken = {
            core.id
            for core in candidate
        }

        free = [
            core
            for core in free
            if core.id not in taken
        ]

    result.shared = [
        core.id
        for core in free
    ]

    if (
        result.light
        and not result.shared
    ):

        result.feasible = False

        result.reason = (
            "heavy tasks consumed every core; "
            "no shared cores remain for light tasks"
        )

    return result


def _choose_cluster(
    task: Task,
    free: List[Core],
) -> List[Core] | None:
    """
    Find a valid uniform-speed cluster.

    Speed classes are tried fastest first.
    """

    speed_classes: Dict[
        float,
        List[Core],
    ] = {}

    for core in free:

        speed_classes.setdefault(
            core.speed,
            [],
        ).append(core)

    speeds = sorted(
        speed_classes,
        reverse=True,
    )

    for speed in speeds:

        available = speed_classes[
            speed
        ]

        needed = required_cores(
            task,
            speed,
        )

        # Critical path cannot fit at this speed.
        if needed == 0:
            continue

        if len(available) >= needed:

            return available[
                :needed
            ]

    return None