import math

ROOM = 2.5
ROBOT_RADIUS = 0.05
STEP = 0.035
GRID_SIZE = 10
WIDTH = ROOM / GRID_SIZE
HEADINGS = ((1, 0), (0, 1), (-1, 0), (0, -1))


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


def progress(start, square):
    return abs(square[0] - start[0]) + abs(square[1] - start[1])


def line_cell(start, goal, k):
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length = abs(dx) + abs(dy)
    if length == 0:
        return start
    nx = (2 * k * abs(dx) + length) // (2 * length)
    ny = k - nx
    return start[0] + (nx if dx >= 0 else -nx), start[1] + (ny if dy >= 0 else -ny)


class GeneratedApproach:
    def __init__(self, action_space, observation_space, primitives):
        pass

    def reset(self, state, info):
        self.cell = self.origin = cell(state["robot"])
        self.goal = cell(state["goal"])
        self.waypoint = center(self.cell)
        free = free_cells(state["obstacles"])
        self.mode = "seek" if free(self.cell) else "stopped"

    def get_action(self, state):
        here = state["robot"]
        if self.mode == "stopped":
            return 0.0, 0.0
        if math.dist(here, self.waypoint) < 1e-9 and self.mode != "finish":
            if self.cell == self.goal:
                self.mode, self.waypoint = "finish", tuple(state["goal"])
            else:
                free = free_cells(state["obstacles"])
                self.cell = (
                    self.seek(free) if self.mode == "seek" else self.follow(free)
                )
                self.waypoint = center(self.cell)
        return steer(here, self.waypoint)

    def next_on_line(self):
        return line_cell(self.origin, self.goal, progress(self.origin, self.cell) + 1)

    def seek(self, free):
        nxt = self.next_on_line()
        if free(nxt):
            return nxt
        blocked = nxt[0] - self.cell[0], nxt[1] - self.cell[1]
        self.heading = (HEADINGS.index(blocked) + 1) % 4
        self.hit = self.cell
        self.on_hit()
        self.first_step = self.wall_step(free)
        return self.first_step

    def wall_step(self, free):
        for turn in (-1, 0, 1, 2):
            heading = (self.heading + turn) % 4
            dx, dy = HEADINGS[heading]
            nxt = self.cell[0] + dx, self.cell[1] + dy
            if free(nxt):
                self.heading = heading
                return nxt
        self.mode = "stopped"
        return self.cell

    def on_hit(self):
        self.best = self.hit
        self.mode = "survey"

    def follow(self, free):
        nxt = self.wall_step(free)
        if self.mode == "survey":
            if math.dist(self.cell, self.goal) < math.dist(self.best, self.goal):
                self.best = self.cell
            if self.cell == self.hit and nxt == self.first_step:
                self.mode = "return"
        if self.mode == "return" and self.cell == self.best:
            self.origin = self.cell
            leave = self.next_on_line()
            if free(leave):
                self.mode = "seek"
                return leave
            self.mode = "stopped"
            return self.cell
        return nxt
