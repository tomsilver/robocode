"""Breadth-first tree search on the same cyclic grid."""

from collections import deque

from grid_search import CARDINAL, neighbors
from navigation import GridPolicy


class GeneratedApproach(GridPolicy):
    """Queue each walk separately, including walks that return to the start."""

    depth_limit = 4

    def find_path(self, start, goal, free):
        # A path belongs to an occurrence. Two visits to one cell can have
        # different parents, including on paths that walk back to the root.
        frontier = deque([(start,)])
        while frontier:
            path = frontier.popleft()
            current = path[-1]
            if current == goal:
                return list(path)
            if len(path) - 1 < self.depth_limit:
                for nxt, _ in neighbors(current, CARDINAL):
                    if free(nxt):
                        frontier.append((*path, nxt))
        return []
