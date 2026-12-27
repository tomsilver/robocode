"""Worklist searches on the navigation grid."""

import heapq
import math

from navigation import GridPolicy

CARDINAL = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))
DIAGONAL = tuple(
    (dx, dy, math.sqrt(2)) for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))
)


def neighbors(current, moves):
    """Neighbors in a fixed order, with edge costs measured in grid units."""
    x, y = current
    return (((x + dx, y + dy), cost) for dx, dy, cost in moves)


def path_to(parent, current):
    """Reconstruct the selected route from the predecessor table."""
    path = []
    while current is not None:
        path.append(current)
        current = parent[current]
    return path[::-1]


def depth_first(start, goal, free, limit):
    """Bounded DFS. A shallower revisit restores the remaining depth."""
    frontier = [(0, start)]
    depth, parent = {start: 0}, {start: None}
    while frontier:
        level, current = frontier.pop()
        if level != depth[current]:
            continue
        if current == goal:
            return path_to(parent, current)
        if level >= limit:
            continue
        for nxt, _ in neighbors(current, CARDINAL):
            if free(nxt) and level + 1 < depth.get(nxt, math.inf):
                depth[nxt], parent[nxt] = level + 1, current
                frontier.append((level + 1, nxt))
    return []


class BestFirst(GridPolicy):
    """Select by priority and replace a cell's predecessor on a cheaper path."""

    budget = 100

    def find_path(self, start, goal, free):
        frontier = [(self.priority(0.0, start, goal), 0.0, start)]
        cost, parent = {start: 0.0}, {start: None}
        selected = 0
        while frontier and selected < self.budget:
            _, g, current = heapq.heappop(frontier)
            if g > cost[current]:
                continue
            selected += 1
            if current == goal:
                return path_to(parent, current)
            for nxt, weight in neighbors(current, CARDINAL + DIAGONAL):
                if not free(nxt):
                    continue
                new_cost = g + weight
                if new_cost < cost.get(nxt, math.inf):
                    cost[nxt], parent[nxt] = new_cost, current
                    heapq.heappush(
                        frontier, (self.priority(new_cost, nxt, goal), new_cost, nxt)
                    )
        return []

    def priority(self, g, square, goal):
        """Primary heap key. All variants share the same secondary tie rules."""
        raise NotImplementedError
