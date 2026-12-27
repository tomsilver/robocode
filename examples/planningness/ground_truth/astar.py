"""A* with a scaled Euclidean heuristic on the eight-neighbor grid."""

import math

from grid_search import BestFirst


class GeneratedApproach(BestFirst):
    """Rank cells by the sum of traveled cost and estimated remaining cost."""

    path_cost_weight = 1.0
    heuristic_weight = 1.0

    def priority(self, g, square, goal):
        return self.path_cost_weight * g + self.heuristic_weight * math.dist(
            square, goal
        )
