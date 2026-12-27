"""Best-first graph search ordered by Euclidean distance to the goal."""

import math

from grid_search import BestFirst


class GeneratedApproach(BestFirst):
    """Expand the queued cell with the smallest remaining distance."""

    def priority(self, g, square, goal):
        return math.dist(square, goal)
