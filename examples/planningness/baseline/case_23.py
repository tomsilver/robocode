import math
import random

ROOM = 2.5
ROBOT_RADIUS = 0.05
STEP = 0.035


def steer(start, target, limit=STEP):
    dx, dy = target[0] - start[0], target[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance <= limit:
        return dx, dy
    return dx * limit / distance, dy * limit / distance


def edge_free(start, end, obstacles):
    if not all(ROBOT_RADIUS <= v <= ROOM - ROBOT_RADIUS for v in (*start, *end)):
        return False
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = dx * dx + dy * dy
    for ox, oy, radius in obstacles:
        t = (
            ((ox - start[0]) * dx + (oy - start[1]) * dy) / length_sq
            if length_sq
            else 0
        )
        t = max(0.0, min(1.0, t))
        if (
            math.hypot(start[0] + t * dx - ox, start[1] + t * dy - oy)
            <= radius + ROBOT_RADIUS
        ):
            return False
    return True


def sample(rng):
    low, high = ROBOT_RADIUS, ROOM - ROBOT_RADIUS
    return rng.uniform(low, high), rng.uniform(low, high)


def extend(nodes, parents, target, obstacles, step_size):
    index = min(range(len(nodes)), key=lambda i: math.dist(nodes[i], target))
    near = nodes[index]
    if near == target:
        return index
    if math.dist(near, target) <= step_size:
        new = target
    else:
        dx, dy = steer(near, target, step_size)
        new = near[0] + dx, near[1] + dy
    if new == near or not edge_free(near, new, obstacles):
        return None
    nodes.append(new)
    parents.append(index)
    return len(nodes) - 1


def branch(nodes, parents, index):
    path = []
    while index >= 0:
        path.append(nodes[index])
        index = parents[index]
    return path[::-1]


class GeneratedApproach:
    iterations = 400
    seed = 7
    step_size = 0.25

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
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        start, goal = tuple(state["robot"]), tuple(state["goal"])
        obstacles = state["obstacles"]
        if not edge_free(start, start, obstacles) or not edge_free(
            goal, goal, obstacles
        ):
            return []
        if start == goal:
            return [start]
        return self.grow(start, goal, obstacles, random.Random(self.seed))

    def grow(self, start, goal, obstacles, rng):
        a, pa = [start], [-1]
        b, pb = [goal], [-1]
        for turn in range(self.iterations):
            target = sample(rng)
            i = extend(a, pa, target, obstacles, self.step_size)
            if i is not None:
                meeting = a[i]
                while True:
                    j = extend(b, pb, meeting, obstacles, self.step_size)
                    if j is None:
                        break
                    if b[j] == meeting:
                        first, second = branch(a, pa, i), branch(b, pb, j)
                        if turn % 2:
                            first, second = second, first
                        return first + list(reversed(second[:-1]))
            a, pa, b, pb = b, pb, a, pa
        return []
