from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class ExecutionSlice:
    core_id: int
    task_id: int
    job_index: int
    node_id: int
    start: float
    finish: float
    stop_reason: str

    @property
    def duration(self) -> float:
        return self.finish - self.start


@dataclass(frozen=True)
class JobResult:
    task_id: int
    job_index: int
    release_time: float
    absolute_deadline: float
    completion_time: Optional[float]
    deadline_missed: Optional[bool]

    @property
    def response_time(self) -> Optional[float]:
        if self.completion_time is None:
            return None
        return self.completion_time - self.release_time


@dataclass
class SimulationResult:
    horizon: float
    jobs: List[JobResult] = field(default_factory=list)
    slices: List[ExecutionSlice] = field(default_factory=list)

    # Observed synchronization time from the simulated timeline.
    spin_time: float = 0.0
    suspend_time: float = 0.0
    ready_wait_time: float = 0.0

    # Adaptive protocol: every spin-or-suspend decision that was made.
    adaptive: Optional[object] = None

    # [PAPER-ALIGNED EXPERIMENTAL MODEL] Jiang et al.: L* = (1 + alpha) L.
    # Simulated processor time added by suspension, i.e. alpha * L per
    # suspended request, charged once for the whole episode. Zero when
    # suspension_alpha is 0, and always zero for FIFO spinning.
    suspension_overhead: float = 0.0
    suspension_events: int = 0

    @property
    def deadline_misses(self) -> List[JobResult]:
        return [
            job
            for job in self.jobs
            if job.deadline_missed is True
        ]

    @property
    def all_deadlines_met(self) -> bool:
        return not self.deadline_misses

    def job(self, task_id: int, job_index: int) -> JobResult:
        for job in self.jobs:
            if job.task_id == task_id and job.job_index == job_index:
                return job
        raise KeyError(f"no result for task {task_id}, job {job_index}")

    def slices_for(
        self,
        task_id: int,
        job_index: int,
        node_id: int,
    ) -> List[ExecutionSlice]:
        return [
            item
            for item in self.slices
            if (
                item.task_id == task_id
                and item.job_index == job_index
                and item.node_id == node_id
            )
        ]
