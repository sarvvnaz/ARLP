import numpy as np

from config import Config
from model import Task


def assign_communication_costs(
    task: Task,
    cfg: Config,
    rng: np.random.Generator,
) -> None:

    average = (
        cfg.ccr
        * task.wcet
    )

    for u, v in task.graph.edges:

        # Dummy vertices are artificial.
        if (
            task.nodes[u].is_dummy
            or task.nodes[v].is_dummy
        ):
            cost = 0.0

        else:
            cost = cfg.pick_comm_cost(
                average,
                rng,
            )

        task.graph.edges[u, v]["comm"] = cost