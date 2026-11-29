from __future__ import annotations

from dataclasses import dataclass
from math import lcm
from typing import List

from .platform import Core
from .resource import Resource
from .task import Task


@dataclass
class TaskSet:
    tasks: List[Task]
    resources: List[Resource]
    cores: List[Core]

    @property
    def total_utilization(self) -> float:
        return sum(
            task.utilization
            for task in self.tasks
        )

    @property
    def local_cores(self) -> List[Core]:
        return [
            core
            for core in self.cores
            if not core.is_edge
        ]

    @property
    def edge_cores(self) -> List[Core]:
        return [
            core
            for core in self.cores
            if core.is_edge
        ]

    @property
    def u_norm(self) -> float:
        m = len(self.local_cores)

        return (
            self.total_utilization / m
            if m
            else 0.0
        )

    @property
    def total_nodes(self) -> int:
        return sum(
            task.num_nodes
            for task in self.tasks
        )

    @property
    def total_critical_sections(self) -> int:
        return sum(
            node.num_critical_sections
            for task in self.tasks
            for node in task.real_nodes()
        )

    def core(self, core_id: int) -> Core:
        for core in self.cores:
            if core.id == core_id:
                return core

        raise KeyError(
            f"unknown core {core_id}"
        )

    def resource(self, resource_id: int) -> Resource:
        for resource in self.resources:
            if resource.id == resource_id:
                return resource

        raise KeyError(
            f"unknown resource R{resource_id}"
        )

    @property
    def hyperperiod(self) -> float:
        if not self.tasks:
            return 0.0

        periods = [
            int(task.period)
            for task in self.tasks
        ]

        value = periods[0]

        for period in periods[1:]:
            value = lcm(value, period)

        return float(value)

    def resource_access_count(
        self,
        resource_id: int,
    ) -> int:

        self.resource(resource_id)

        return sum(
            task.access_count(resource_id)
            for task in self.tasks
        )

    def mapped_core_utilization(
        self,
        core_id: int,
    ) -> float:
        """
        Effective utilization after static mapping:

            sum C_v / (speed_p * T_i)
        """

        core = self.core(core_id)

        return sum(
            core.utilization_of(
                node.wcet,
                task.period,
            )
            for task in self.tasks
            for node in task.real_nodes()
            if node.core_id == core_id
        )
    def task(
        self,
        task_id: int,
    ) -> Task:

        for task in self.tasks:

            if task.id == task_id:
                return task

        raise KeyError(
            f"unknown task {task_id}"
        )