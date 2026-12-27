import math
from collections import deque

ROOM = 2.5
ROBOT_RADIUS = 0.05
STEP = 0.035
GRID_SIZE = 10
WIDTH = ROOM / GRID_SIZE
CARDINAL = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))


def steer(start, target, limit=STEP):
    dx, dy = target[0] - start[0], target[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance <= limit:
        return dx, dy
    return dx * limit / distance, dy * limit / distance


def cell(point):
    return math.floor(point[0] / WIDTH), math.floor(point[1] / WIDTH)


def center(square):
    return (square[0] + 0.5) * WIDTH, (square[1] + 0.5) * WIDTH


def free_cells(obstacles):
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


def neighbors(current, moves):
    x, y = current
    return (((x + dx, y + dy), cost) for dx, dy, cost in moves)


def path_to(parent, current):
    path = []
    while current is not None:
        path.append(current)
        current = parent[current]
    return path[::-1]


class GeneratedApproach:
    depth_limit = 24

    def __init__(self, action_space, observation_space, primitives):
        pass

    def reset(self, state, info):
        self.path = self.prepare(state)

    def get_action(self, state):
        here = state["robot"]
        while self.path and math.dist(here, self.path[0]) < 1e-9:
            self.path.pop(0)
        return steer(here, self.path[0]) if self.path else (0.0, 0.0)

    def prepare(self, state):
        start, goal = cell(state["robot"]), cell(state["goal"])
        free = free_cells(state["obstacles"])
        if not free(start) or not free(goal):
            return []
        cells = self.build(start, goal, free)
        if not cells:
            return []
        return [center(c) for c in cells] + [tuple(state["goal"])]

    def build(self, start, goal, free):
        pending = deque([start])
        depth, parent = {start: 0}, {start: None}
        while pending:
            current = self.take(pending)
            if current == goal:
                return path_to(parent, current)
            if depth[current] >= self.depth_limit:
                continue
            for nxt, _ in neighbors(current, CARDINAL):
                if free(nxt) and nxt not in parent:
                    depth[nxt], parent[nxt] = depth[current] + 1, current
                    pending.append(nxt)
        return []

    @staticmethod
    def take(pending):
        return pending.popleft()
