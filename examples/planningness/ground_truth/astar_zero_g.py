"""A* mutation that removes path cost from the priority."""

from astar import GeneratedApproach as AStar


class GeneratedApproach(AStar):
    """The primary heap key reduces to remaining distance."""

    path_cost_weight = 0.0
