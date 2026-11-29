"""
NOT IMPLEMENTED IN THE FINAL PROJECT - MSRP is retained, not used.

======================================================================
MSRP is the protocol named in the original specification's title, and a
working implementation is kept here for reference and reproducibility.
It is NOT part of the final architecture and is unreachable from the
runtime: Simulator rejects protocol="msrp", so nothing can select it.

Why it is not used. MSRP's analysis targets SEQUENTIAL tasks under
partitioned scheduling. The final architecture is parallel DAG tasks under
federated scheduling, for which Dinh's FIFO spin locks and Jiang's LPP
suspension are the mechanisms with published blocking analyses.

It is also already incompatible with the current pipeline: MSRP requires a
per-vertex core binding (node.core_id), which the whole-task placement path
deliberately leaves unset. Building MSRP metadata against a modern
allocation plan raised "node must be mapped" well before this isolation -
a pre-existing condition, not one introduced by disabling it.

To restore: re-add "msrp" to the protocol whitelist in Simulator.__init__
and supply a task set carrying per-vertex core bindings.
======================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Tuple

from model import TaskSet


@dataclass(frozen=True)
class MSRPMetadata:
    """Static SRP/MSRP metadata derived after node-to-core mapping."""

    task_preemption_level: Dict[int, float]
    tasks_by_core: Dict[int, FrozenSet[int]]
    resource_access_cores: Dict[int, FrozenSet[int]]

    local_resources: FrozenSet[int]
    global_resources: FrozenSet[int]

    local_ceiling: Dict[Tuple[int, int], float]
    global_ceiling: Dict[Tuple[int, int], float]

    def is_global(self, resource_id: int) -> bool:
        return resource_id in self.global_resources

    def is_local(self, resource_id: int) -> bool:
        return resource_id in self.local_resources

    def ceiling(self, resource_id: int, core_id: int) -> float:
        key = (resource_id, core_id)

        if resource_id in self.global_resources:
            if key not in self.global_ceiling:
                raise KeyError(
                    f"no global MSRP ceiling for resource {resource_id} "
                    f"on core {core_id}"
                )
            return self.global_ceiling[key]

        if resource_id in self.local_resources:
            if key not in self.local_ceiling:
                raise KeyError(
                    f"no local SRP ceiling for resource {resource_id} "
                    f"on core {core_id}"
                )
            return self.local_ceiling[key]

        raise KeyError(f"resource {resource_id} has no mapped accesses")


def preemption_level(period: float) -> float:
    """
    EDF/SRP preemption level representation.

    Under EDF, SRP preemption levels are inversely proportional to periods.
    We use the monotonic representation lambda_i = 1 / T_i.
    """

    if period <= 0:
        raise ValueError("period must be > 0")
    return 1.0 / period


def build_msrp_metadata(taskset: TaskSet) -> MSRPMetadata:
    """
    Build static MSRP metadata from the fixed physical-core mapping.

    Integration adaptation for this DAG project:
      - a resource used by mapped critical sections on exactly one physical
        core is local;
      - a resource used on two or more physical cores is global.
    """

    levels: Dict[int, float] = {
        task.id: preemption_level(task.period)
        for task in taskset.tasks
    }

    tasks_by_core_mut = {
        core.id: set()
        for core in taskset.cores
    }

    access_cores_mut = {
        resource.id: set()
        for resource in taskset.resources
    }

    access_tasks_by_core: Dict[Tuple[int, int], set[int]] = {}

    for task in taskset.tasks:
        for node in task.real_nodes():
            if node.core_id is None:
                raise ValueError(
                    f"task {task.id} node {node.id} must be mapped "
                    "before MSRP metadata is constructed"
                )

            core_id = node.core_id

            if core_id not in tasks_by_core_mut:
                raise ValueError(
                    f"task {task.id} node {node.id} uses unknown core "
                    f"{core_id}"
                )

            tasks_by_core_mut[core_id].add(task.id)

            for segment in node.segments:
                resource_id = segment.resource_id
                if resource_id is None:
                    continue

                if resource_id not in access_cores_mut:
                    raise ValueError(f"unknown resource {resource_id}")

                access_cores_mut[resource_id].add(core_id)
                access_tasks_by_core.setdefault(
                    (resource_id, core_id), set()
                ).add(task.id)

    local_resources = frozenset(
        resource_id
        for resource_id, cores in access_cores_mut.items()
        if len(cores) == 1
    )

    global_resources = frozenset(
        resource_id
        for resource_id, cores in access_cores_mut.items()
        if len(cores) > 1
    )

    local_ceiling: Dict[Tuple[int, int], float] = {}

    for resource_id in local_resources:
        core_id = next(iter(access_cores_mut[resource_id]))
        task_ids = access_tasks_by_core[(resource_id, core_id)]
        local_ceiling[(resource_id, core_id)] = max(
            levels[task_id]
            for task_id in task_ids
        )

    # Original MSRP requires, for every global resource and processor,
    # a ceiling >= the maximum preemption level of tasks assigned there.
    # We choose equality, the smallest ceiling satisfying that rule.
    global_ceiling: Dict[Tuple[int, int], float] = {}

    for resource_id in global_resources:
        for core_id, task_ids in tasks_by_core_mut.items():
            if not task_ids:
                continue
            global_ceiling[(resource_id, core_id)] = max(
                levels[task_id]
                for task_id in task_ids
            )

    return MSRPMetadata(
        task_preemption_level=levels,
        tasks_by_core={
            core_id: frozenset(task_ids)
            for core_id, task_ids in tasks_by_core_mut.items()
        },
        resource_access_cores={
            resource_id: frozenset(cores)
            for resource_id, cores in access_cores_mut.items()
        },
        local_resources=local_resources,
        global_resources=global_resources,
        local_ceiling=local_ceiling,
        global_ceiling=global_ceiling,
    )
