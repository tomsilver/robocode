"""A reproducible, uniformly random heading on each action call."""

import math
import random

from navigation import STEP, Policy


class GeneratedApproach(Policy):
    """Reset the random heading sequence at each episode boundary."""

    seed = 7
    rng: random.Random

    def reset(self, state, info):
        self.rng = random.Random(self.seed)

    def get_action(self, state):
        angle = self.rng.uniform(0, math.tau)
        return STEP * math.cos(angle), STEP * math.sin(angle)
