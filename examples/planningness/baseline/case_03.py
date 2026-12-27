import math

STEP = 0.035


def steer(start, target, limit=STEP):
    dx, dy = target[0] - start[0], target[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance <= limit:
        return dx, dy
    return dx * limit / distance, dy * limit / distance


class GeneratedApproach:
    def __init__(self, action_space, observation_space, primitives):
        pass

    def reset(self, state, info):
        pass

    def get_action(self, state):
        return steer(state["robot"], state["goal"])
