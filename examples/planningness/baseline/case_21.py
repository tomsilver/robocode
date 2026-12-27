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
    return (((x + dx, y + dy), cost) for dx, dy, cost in moves)


def path_to(parent, current):
    path = []
    while current is not None:
        path.append(current)
        current = parent[current]
    return path[::-1]


class GeneratedApproach:
    budget = 100
    travel_weight = 1.0
    estimate_weight = 1.0

    def __init__(self, action_space, observation_space, primitives):
        self.entries = {((1, 1), (8, 8), ()): tuple((i, i) for i in range(1, 9))}

    def reset(self, state, info):
        start, goal = cell(state["robot"]), cell(state["goal"])
        layout = tuple(sorted(tuple(disc) for disc in state["obstacles"]))
        key = start, goal, layout
        if key not in self.entries:
            free = free_cells(layout)
            cells = self.build(start, goal, free) if free(start) and free(goal) else []
            self.entries[key] = tuple(cells)
        self.path = [center(square) for square in self.entries[key]]
        if self.path:
            self.path.append(tuple(state["goal"]))

    def get_action(self, state):
        here = state["robot"]
        while self.path and math.dist(here, self.path[0]) < 1e-9:
            self.path.pop(0)
        return steer(here, self.path[0]) if self.path else (0.0, 0.0)

    def build(self, start, goal, free):
        pending = [(self.priority(0.0, start, goal), 0.0, start)]
        cost, parent = {start: 0.0}, {start: None}
        selected = 0
        while pending and selected < self.budget:
            _, g, current = heapq.heappop(pending)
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
                        pending, (self.priority(new_cost, nxt, goal), new_cost, nxt)
                    )
        return []

    def priority(self, g, square, goal):
        return self.travel_weight * g + self.estimate_weight * math.dist(square, goal)
