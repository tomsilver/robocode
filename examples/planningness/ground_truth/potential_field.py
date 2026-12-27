"""Follow the local attractive and repulsive potential gradient."""

import math

from navigation import ROBOT_RADIUS, Policy, steer


class GeneratedApproach(Policy):
    """Sum goal attraction and finite-range obstacle repulsion at the robot."""

    influence = 0.25
    repulsion = 0.002

    def get_action(self, state):
        x, y = state["robot"]
        fx, fy = state["goal"][0] - x, state["goal"][1] - y
        for ox, oy, radius in state["obstacles"]:
            dx, dy = x - ox, y - oy
            distance = math.hypot(dx, dy)
            clearance = max(distance - radius - ROBOT_RADIUS, 1e-6)
            if distance > 0 and clearance < self.influence:
                magnitude = (
                    self.repulsion * (1 / clearance - 1 / self.influence) / clearance**2
                )
                fx += magnitude * dx / distance
                fy += magnitude * dy / distance
        return steer((0.0, 0.0), (fx, fy))
