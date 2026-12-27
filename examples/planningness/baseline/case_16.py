import math
import random

STEP = 0.035


class GeneratedApproach:
    seed = 7

    def __init__(self, action_space, observation_space, primitives):
        pass

    def reset(self, state, info):
        self.rng = random.Random(self.seed)

    def get_action(self, state):
        angle = self.rng.uniform(0, math.tau)
        return STEP * math.cos(angle), STEP * math.sin(angle)
