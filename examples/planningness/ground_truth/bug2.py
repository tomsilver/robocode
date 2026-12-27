"""Grid Bug2. Leave the wall on the original M-line closer to the goal."""

from bug_navigation import BugPolicy, line_cell, progress


class GeneratedApproach(BugPolicy):
    """Use the original digital line and hit point to decide when to leave."""

    def on_hit(self):
        self.mode = "boundary"

    def follow(self, free):
        k = progress(self.origin, self.cell)
        if (
            progress(self.origin, self.hit) < k < progress(self.origin, self.goal)
            and line_cell(self.origin, self.goal, k) == self.cell
            and free(self.next_on_line())
        ):
            self.mode = "seek"
            return self.next_on_line()
        nxt = self.wall_step(free)
        if self.cell == self.hit and nxt == self.first_step:
            self.mode = "stopped"
            return self.cell
        return nxt
