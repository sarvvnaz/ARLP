"""
Protocol-specific blocking analysis.

``fifo_spin``  Dinh et al., FIFO-ordered spin locks for parallel tasks under
               federated scheduling.

``lpp``        Jiang et al., LPP suspension-based semaphores.
"""

from .fifo_allocation import (
    FifoAllocationResult,
    allocate_with_fifo_blocking,
    contention_sets_by_server,
    cross_server_resources,
)

from .lpp import (
    LppBlocking,
    LppFixedPointResult,
    delta,
    eta,
    f_term,
    inflated_critical_section,
    inter_task_s_idle,
    intra_task_s_idle,
    lpp_fixed_point,
    response_time_bound,
)

from .lpp_allocation import (
    LppAllocationResult,
    allocate_with_lpp_blocking,
)

from .fifo_spin import (
    FifoBlocking,
    FifoFixedPointResult,
    TaskBlocking,
    critical_path_blocking,
    fifo_fixed_point,
    inter_task_cp_blocking,
    inter_task_work_blocking,
    intra_task_cp_blocking,
    intra_task_work_blocking,
    max_critical_section,
    njobs,
    request_count,
    required_cores_with_blocking,
    work_blocking,
)

__all__ = [
    "LppBlocking",
    "LppFixedPointResult",
    "LppAllocationResult",
    "allocate_with_lpp_blocking",
    "lpp_fixed_point",
    "response_time_bound",
    "f_term",
    "eta",
    "delta",
    "intra_task_s_idle",
    "inter_task_s_idle",
    "inflated_critical_section",
    "FifoAllocationResult",
    "allocate_with_fifo_blocking",
    "contention_sets_by_server",
    "cross_server_resources",
    "FifoBlocking",
    "FifoFixedPointResult",
    "TaskBlocking",
    "njobs",
    "request_count",
    "max_critical_section",
    "intra_task_work_blocking",
    "intra_task_cp_blocking",
    "inter_task_work_blocking",
    "inter_task_cp_blocking",
    "work_blocking",
    "critical_path_blocking",
    "required_cores_with_blocking",
    "fifo_fixed_point",
]
