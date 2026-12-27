"""Depth-first graph search with a depth limit."""

from grid_search import depth_first
from navigation import GridPolicy


class GeneratedApproach(GridPolicy):
    """Use a stack and retain the shallowest discovery of each cell."""

    depth_limit = 24

    def find_path(self, start, goal, free):
        return depth_first(start, goal, free, self.depth_limit)
