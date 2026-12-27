"""Motion and grid geometry shared by DiscWorld policies."""

import math

ROOM = 2.5
ROBOT_RADIUS = 0.05
STEP = 0.035
GRID_SIZE = 10
WIDTH = ROOM / GRID_SIZE
Cell = tuple[int, int]
Point = tuple[float, float]


def steer(start, target, limit=STEP):
    """A displacement along the segment, stopping exactly at a nearby target."""
    dx, dy = target[0] - start[0], target[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance <= limit:
        return dx, dy
    return dx * limit / distance, dy * limit / distance


def cell(point):
    """Grid cell containing a physical position inside the room."""
    return math.floor(point[0] / WIDTH), math.floor(point[1] / WIDTH)


def center(square):
    """Physical position of a grid cell's center."""
    return (square[0] + 0.5) * WIDTH, (square[1] + 0.5) * WIDTH


def free_cells(obstacles):
    """A cell is open if its entire square clears every robot-inflated disc."""

    def free(square):
        i, j = square
        if not (0 <= i < GRID_SIZE and 0 <= j < GRID_SIZE):
            return False
        x, y = center(square)
        return all(
            math.hypot(max(abs(x - ox) - WIDTH / 2, 0), max(abs(y - oy) - WIDTH / 2, 0))
            > r + ROBOT_RADIUS
            for ox, oy, r in obstacles
        )

    return free


class Policy:
    """DiscWorld's GeneratedApproach constructor and episode reset hook."""

    def __init__(self, action_space, observation_space, primitives):
        """Accept the spaces and primitives supplied by the policy runner."""

    def reset(self, state, info):
        """Stateless policies have no episode state to initialize."""

    def get_action(self, state):
        """Return the next physical displacement."""
        raise NotImplementedError


class WaypointPolicy(Policy):
    """Plan once per reset and physically follow the returned waypoints."""

    path: list[Point]

    def reset(self, state, info):
        self.path = self.plan(state)

    def plan(self, state):
        """Return a complete waypoint sequence, or an empty list on failure."""
        raise NotImplementedError

    def get_action(self, state):
        here = state["robot"]
        while self.path and math.dist(here, self.path[0]) < 1e-9:
            self.path.pop(0)
        return steer(here, self.path[0]) if self.path else (0.0, 0.0)


class GridPolicy(WaypointPolicy):
    """Translate a path of cells into executable DiscWorld waypoints."""

    def plan(self, state):
        start, goal = cell(state["robot"]), cell(state["goal"])
        free = free_cells(state["obstacles"])
        if not free(start) or not free(goal):
            return []
        cells = self.find_path(start, goal, free)
        if not cells:
            return []
        return [center(c) for c in cells] + [tuple(state["goal"])]

    def find_path(self, start, goal, free):
        """Return the grid path including both endpoints."""
        raise NotImplementedError
