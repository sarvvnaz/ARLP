from __future__ import annotations

from dataclasses import dataclass
from typing import List

from model import Task, TaskSet


HEAVY_THRESHOLD = 1.0


def is_heavy(task: Task) -> bool:
    """
    Heavy iff nominal task utilization exceeds one:

        U_i = C_i / D_i > 1

    Since this project uses D_i = T_i:

        U_i = C_i / T_i
    """
    return task.utilization > HEAVY_THRESHOLD


def is_light(task: Task) -> bool:
    return not is_heavy(task)


@dataclass(frozen=True)
class Classification:
    heavy: List[int]
    light: List[int]


def classify(taskset: TaskSet) -> Classification:
    return Classification(
        heavy=[
            task.id
            for task in taskset.tasks
            if is_heavy(task)
        ],
        light=[
            task.id
            for task in taskset.tasks
            if is_light(task)
        ],
    )