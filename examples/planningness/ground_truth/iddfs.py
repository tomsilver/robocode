"""A self-contained iterative-deepening DFS policy for DiscWorld."""

import math

GRID_SIZE = 10
CELL_WIDTH = 2.5 / GRID_SIZE
ROBOT_RADIUS = 0.05
STEP = 0.035
CARDINAL = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))


def neighbors(current, moves):
    """Yield adjacent cells and their costs in the policy's fixed order."""
    x, y = current
    return (((x + dx, y + dy), cost) for dx, dy, cost in moves)


def path_to(parent, current):
    """Follow predecessor links back to the start."""
    path = []
    while current is not None:
        path.append(current)
        current = parent[current]
    return path[::-1]


def depth_first(start, goal, free, limit):
    """Run one bounded DFS, reopening a cell when a shallower route reaches it."""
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


def cell(point):
    """Return the grid cell containing a physical position."""
    return math.floor(point[0] / CELL_WIDTH), math.floor(point[1] / CELL_WIDTH)


def center(square):
    """Return the waypoint at the center of a grid cell."""
    return (square[0] + 0.5) * CELL_WIDTH, (square[1] + 0.5) * CELL_WIDTH


def free_cells(obstacles):
    """A cell is traversable when its entire square clears each inflated disc."""
    half = CELL_WIDTH / 2

    def free(square):
        i, j = square
        if not (0 <= i < GRID_SIZE and 0 <= j < GRID_SIZE):
            return False
        x, y = center(square)
        return all(
            math.hypot(max(abs(x - ox) - half, 0), max(abs(y - oy) - half, 0))
            > radius + ROBOT_RADIUS
            for ox, oy, radius in obstacles
        )

    return free


class GeneratedApproach:
    """Plan once per reset and follow the first route found by iterative deepening."""

    depth_limit = 24

    def __init__(self, action_space, observation_space, primitives):
        self.path: list[tuple[float, float]] = []

    def find_path(self, start, goal, free):
        """Start a fresh DFS at each limit, including zero and the maximum."""
        for limit in range(self.depth_limit + 1):
            path = depth_first(start, goal, free, limit)
            if path:
                return path
        return []

    def plan(self, state):
        """Convert the grid route to waypoints and append the exact task target."""
        start, goal = cell(state["robot"]), cell(state["goal"])
        free = free_cells(state["obstacles"])
        if not free(start) or not free(goal):
            return []
        cells = self.find_path(start, goal, free)
        if not cells:
            return []
        return [center(c) for c in cells] + [tuple(state["goal"])]

    def reset(self, state, info):
        self.path = self.plan(state)

    def get_action(self, state):
        """Take one bounded step toward the next waypoint."""
        here = state["robot"]
        while self.path and math.dist(here, self.path[0]) < 1e-9:
            self.path.pop(0)
        if not self.path:
            return (0.0, 0.0)
        target = self.path[0]
        dx, dy = target[0] - here[0], target[1] - here[1]
        distance = math.hypot(dx, dy)
        if distance <= STEP:
            return dx, dy
        return dx * STEP / distance, dy * STEP / distance
