import math

ROBOT_RADIUS = 0.05
STEP = 0.035
GRID_SIZE = 10
CARDINAL = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))
CELL_WIDTH = 2.5 / GRID_SIZE


def cell(point):
    return math.floor(point[0] / CELL_WIDTH), math.floor(point[1] / CELL_WIDTH)


def center(square):
    return (square[0] + 0.5) * CELL_WIDTH, (square[1] + 0.5) * CELL_WIDTH


def free_cells(obstacles):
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


def neighbors(current, moves):
    x, y = current
    return (((x + dx, y + dy), cost) for dx, dy, cost in moves)


def path_to(parent, current):
    path = []
    while current is not None:
        path.append(current)
        current = parent[current]
    return path[::-1]


def walk(start, goal, free, limit):
    pending = [(0, start)]
    depth, parent = {start: 0}, {start: None}
    while pending:
        level, current = pending.pop()
        if level != depth[current]:
            continue
        if current == goal:
            return path_to(parent, current)
        if level >= limit:
            continue
        for nxt, _ in neighbors(current, CARDINAL):
            if free(nxt) and level + 1 < depth.get(nxt, math.inf):
                depth[nxt], parent[nxt] = level + 1, current
                pending.append((level + 1, nxt))
    return []


class GeneratedApproach:
    depth_limit = 24

    def __init__(self, action_space, observation_space, primitives):
        self.path: list[tuple[float, float]] = []

    def build(self, start, goal, free):
        for limit in range(self.depth_limit + 1):
            path = walk(start, goal, free, limit)
            if path:
                return path
        return []

    def prepare(self, state):
        start, goal = cell(state["robot"]), cell(state["goal"])
        free = free_cells(state["obstacles"])
        if not free(start) or not free(goal):
            return []
        cells = self.build(start, goal, free)
        if not cells:
            return []
        return [center(c) for c in cells] + [tuple(state["goal"])]

    def reset(self, state, info):
        self.path = self.prepare(state)

    def get_action(self, state):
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
