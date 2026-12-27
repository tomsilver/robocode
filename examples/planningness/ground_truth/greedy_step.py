"""Reactive steering straight toward the observed goal."""

from navigation import Policy, steer


class GeneratedApproach(Policy):
    """Take a bounded step along the robot-to-goal segment."""

    def get_action(self, state):
        return steer(state["robot"], state["goal"])
