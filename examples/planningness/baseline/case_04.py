import heapq
import math

ROOM = 2.5
ROBOT_RADIUS = 0.05
STEP = 0.035
GRID_SIZE = 10
WIDTH = ROOM / GRID_SIZE
CARDINAL = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))
DIAGONAL = tuple(
    (dx, dy, math.sqrt(2)) for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))
)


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
    return (((x + dx, y + dy), weight) for dx, dy, weight in moves)


def path_to(previous, current):
    path = []
    while current is not None:
        path.append(current)
        current = previous[current]
    return path[::-1]


class GeneratedApproach:
    budget = 100
    scale = 1.0
    factor = 1.0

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
        cells = self.dijkstra(start, goal, free)
        if not cells:
            return []
        return [center(c) for c in cells] + [tuple(state["goal"])]

    def dijkstra(self, start, goal, free):
        queue = [(self.order(0.0, start, goal), 0.0, start)]
        distances, previous = {start: 0.0}, {start: None}
        selected = 0
        while queue and selected < self.budget:
            _, g, current = heapq.heappop(queue)
            if g > distances[current]:
                continue
            selected += 1
            if current == goal:
                return path_to(previous, current)
            for nxt, weight in neighbors(current, CARDINAL + DIAGONAL):
                if not free(nxt):
                    continue
                new_cost = g + weight
                if new_cost < distances.get(nxt, math.inf):
                    distances[nxt], previous[nxt] = new_cost, current
                    heapq.heappush(
                        queue, (self.order(new_cost, nxt, goal), new_cost, nxt)
                    )
        return []

    def order(self, g, square, goal):
        return self.scale * g + self.factor * math.dist(square, goal)
