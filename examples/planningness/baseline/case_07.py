import math

import numpy as np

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
        allowed = np.array(
            [[free((x, y)) for y in range(GRID_SIZE)] for x in range(GRID_SIZE)]
        )
        arrival = np.full(allowed.shape, -1, dtype=int)
        band = np.zeros_like(allowed)
        band[start] = True
        arrival[start] = 0
        level = 0
        while arrival[goal] < 0 and band.any() and level < self.depth_limit:
            adjacent = np.zeros_like(band)
            adjacent[1:, :] |= band[:-1, :]
            adjacent[:-1, :] |= band[1:, :]
            adjacent[:, 1:] |= band[:, :-1]
            adjacent[:, :-1] |= band[:, 1:]
            band = adjacent & allowed & (arrival < 0)
            level += 1
            arrival[band] = level
        if arrival[goal] < 0:
            return []
        path = [goal]
        for level in range(arrival[goal] - 1, -1, -1):
            x, y = path[-1]
            for dx, dy, _ in CARDINAL:
                previous = x + dx, y + dy
                if free(previous) and arrival[previous] == level:
                    path.append(previous)
                    break
        return path[::-1]
