"""A* mutation that removes the heuristic term from the priority."""

from astar import GeneratedApproach as AStar


class GeneratedApproach(AStar):
    """The primary heap key reduces to accumulated cost."""

    heuristic_weight = 0.0
