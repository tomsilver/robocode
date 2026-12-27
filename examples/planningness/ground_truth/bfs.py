"""Breadth-first graph search with a depth limit."""

from collections import deque

from grid_search import CARDINAL, neighbors, path_to
from navigation import GridPolicy


class GeneratedApproach(GridPolicy):
    """Mark each cell when enqueued and select the oldest cell first."""

    depth_limit = 24

    def find_path(self, start, goal, free):
        frontier = deque([start])
        depth, parent = {start: 0}, {start: None}
        while frontier:
            current = self.take(frontier)
            if current == goal:
                return path_to(parent, current)
            if depth[current] >= self.depth_limit:
                continue
            for nxt, _ in neighbors(current, CARDINAL):
                if free(nxt) and nxt not in parent:
                    depth[nxt], parent[nxt] = depth[current] + 1, current
                    frontier.append(nxt)
        return []

    @staticmethod
    def take(frontier):
        """Select the next cell from the queue."""
        return frontier.popleft()
