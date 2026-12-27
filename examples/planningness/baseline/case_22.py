import math

ROBOT_RADIUS = 0.05
STEP = 0.035


def steer(start, target, limit=STEP):
    dx, dy = target[0] - start[0], target[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance <= limit:
        return dx, dy
    return dx * limit / distance, dy * limit / distance


class GeneratedApproach:
    influence = 0.25
    repulsion = 0.002

    def __init__(self, action_space, observation_space, primitives):
        pass

    def reset(self, state, info):
        pass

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
