from collections import defaultdict
from typing import Dict, List

import numpy as np

from config import Config
from model import Node, Resource, Segment, Task

from .random_split import randfixedsum


def generate_resources(
    tasks: List[Task],
    cfg: Config,
    rng: np.random.Generator,
) -> List[Resource]:

    resources = [
        Resource(id=q)
        for q in range(
            1,
            cfg.num_resources + 1,
        )
    ]

    per_node: Dict[
        tuple[int, int],
        List[int],
    ] = defaultdict(list)

    task_ids = [
        task.id
        for task in tasks
    ]

    task_by_id = {
        task.id: task
        for task in tasks
    }

    for resource in resources:

        for _ in range(
            cfg.accesses_per_resource
        ):

            task_id = int(
                rng.choice(task_ids)
            )

            task = task_by_id[task_id]

            nodes = task.real_nodes()

            node = nodes[
                int(
                    rng.integers(
                        len(nodes)
                    )
                )
            ]

            per_node[
                (task_id, node.id)
            ].append(resource.id)

    for task in tasks:

        for node in task.real_nodes():

            build_node_body(
                node,
                per_node[
                    (task.id, node.id)
                ],
                cfg.csp,
                rng,
            )

    return resources


def build_node_body(
    node: Node,
    resource_ids: List[int],
    csp: float,
    rng: np.random.Generator,
) -> None:

    resource_ids = list(resource_ids)

    count = len(resource_ids)

    if count == 0:
        node.segments = [
            Segment(node.wcet)
        ]
        return

    rng.shuffle(resource_ids)

    # [PROJECT] csp is a FRACTION: 0.5 means 50% of this vertex's execution
    # is spent inside critical sections. The invariant
    #
    #     normal_total + critical_total = node.wcet
    #
    # holds for every value, so decomposition never adds work.
    critical_total = (
        node.wcet
        * csp
    )

    normal_total = (
        node.wcet
        - critical_total
    )

    critical_lengths = randfixedsum(
        count,
        critical_total,
        rng,
    )

    normal_lengths = randfixedsum(
        count + 1,
        normal_total,
        rng,
    )

    segments = []

    for index in range(count):

        segments.append(
            Segment(
                float(
                    normal_lengths[index]
                )
            )
        )

        segments.append(
            Segment(
                float(
                    critical_lengths[index]
                ),
                resource_id=resource_ids[index],
            )
        )

    segments.append(
        Segment(
            float(
                normal_lengths[count]
            )
        )
    )

    node.segments = segments