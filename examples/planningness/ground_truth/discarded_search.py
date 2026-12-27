"""Compute a BFS path at reset, discard it, and steer using the current goal."""

from bfs import GeneratedApproach as BreadthFirst
from navigation import steer


class GeneratedApproach(BreadthFirst):
    """Steer directly on every action after running BFS at initialization."""

    def reset(self, state, info):
        self.plan(state)

    def get_action(self, state):
        return steer(state["robot"], state["goal"])
