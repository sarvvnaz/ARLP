"""
Processor allocation.

``homogeneous`` - DEFAULT federated core sizing on identical processors,
                  m_i = ceil((C - L)/(D - L)) from Dinh Lemma 1 / Jiang
                  Section 5 / Voudouris Eq. (9) specialized.
``candidate``   - per-task / per-server candidate evaluation, the offloading
                  integration layer.
``offload``     - task-level offloading cost interface.
``voudouris``   - OPTIONAL unrelated-platform extension: PV, FTSC, minimum
                  capacity, makespan. Correct and tested, but NOT the
                  default path: the current platform is homogeneous within
                  each server, so per-core ranking adds no information.

``classification`` and ``federated`` are the OLD pre-offloading allocator:
a global heavy/light split (U_i > 1) followed by uniform-speed cluster
selection. They are retained only so the existing HEFT pipeline and its
tests keep running, and are NOT part of the new mapping path. Nothing in
``candidate`` imports them.
"""

from .allocator import (
    AllocationPlan,
    TaskPlacement,
    allocate_taskset,
    allocation_order,
    peak_processor_demand,
)

from .candidate import (
    AllocationStrategy,
    CandidateAllocation,
    ExecutionMode,
    PlatformState,
    SequentialCorePolicy,
    SequentialOption,
    evaluate_task_on_all_servers,
    evaluate_task_on_server,
    select_candidate,
)

from .homogeneous import (
    ClusterSizing,
    SizingStep,
    required_cores,
    response_bound,
    scaled_span,
    scaled_work,
    size_federated_cluster,
    utilization,
)

from .offload import (
    AggregateCcrOffload,
    NoOffloadCost,
    OffloadModel,
    offload_model_from_config,
)

from .voudouris import (
    FtscResult,
    c_min,
    cluster_value,
    critical_path_workload,
    ftsc,
    inflated_pseudo_workload,
    inflated_workload,
    makespan,
    minimum_capacity,
    processor_value,
    sequential_execution_time,
    single_processor_utilization,
    speed,
    speed_preference,
    total_workload,
    vertex_wcet_on_processor,
)

__all__ = [
    "AllocationPlan",
    "TaskPlacement",
    "allocate_taskset",
    "allocation_order",
    "peak_processor_demand",
    "AllocationStrategy",
    "CandidateAllocation",
    "ClusterSizing",
    "SizingStep",
    "required_cores",
    "response_bound",
    "scaled_work",
    "scaled_span",
    "size_federated_cluster",
    "utilization",
    "ExecutionMode",
    "PlatformState",
    "SequentialCorePolicy",
    "SequentialOption",
    "evaluate_task_on_server",
    "evaluate_task_on_all_servers",
    "select_candidate",
    "OffloadModel",
    "NoOffloadCost",
    "AggregateCcrOffload",
    "offload_model_from_config",
    "FtscResult",
    "ftsc",
    "vertex_wcet_on_processor",
    "c_min",
    "speed",
    "speed_preference",
    "total_workload",
    "critical_path_workload",
    "sequential_execution_time",
    "single_processor_utilization",
    "minimum_capacity",
    "inflated_workload",
    "inflated_pseudo_workload",
    "makespan",
    "processor_value",
    "cluster_value",
]
