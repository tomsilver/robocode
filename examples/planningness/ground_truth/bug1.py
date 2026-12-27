"""Grid Bug1. Survey a full boundary, return to its closest point, then leave."""

import math

from bug_navigation import BugPolicy
from navigation import Cell


class GeneratedApproach(BugPolicy):
    """Remember the closest visited boundary cell and walk back to it."""

    best: Cell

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
