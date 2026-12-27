"""Local sensing and wall following for the four-connected grid Bug policies."""

import math

from navigation import Cell, Point, Policy, cell, center, free_cells, steer

# Counterclockwise. Turning right subtracts one from a heading.
HEADINGS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def progress(start, square):
    """Number of cardinal steps from start along a monotone digital line."""
    return abs(square[0] - start[0]) + abs(square[1] - start[1])


def line_cell(start, goal, k):
    """Cell k of the digital straight line. Compute just the requested cell."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length = abs(dx) + abs(dy)
    if length == 0:
        return start
    # Round k * abs(dx) / length to the nearest integer, breaking ties up.
    nx = (2 * k * abs(dx) + length) // (2 * length)
    ny = k - nx
    return start[0] + (nx if dx >= 0 else -nx), start[1] + (ny if dy >= 0 else -ny)


class BugPolicy(Policy):
    """Decide on one grid step only after physically reaching the current cell."""

    cell: Cell
    origin: Cell
    goal: Cell
    waypoint: Point
    mode: str
    heading: int
    hit: Cell
    first_step: Cell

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
        """One cardinal move along the active goal-seeking line."""
        return line_cell(self.origin, self.goal, progress(self.origin, self.cell) + 1)

    def seek(self, free):
        """Advance directly or begin a wall circuit at the blocked step."""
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
        """Keep the wall on the right, sensing only adjacent cells."""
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
        """Set the boundary-following phase and its landmarks."""
        raise NotImplementedError

    def follow(self, free):
        """Choose the next physical move using the variant's leave rule."""
        raise NotImplementedError
