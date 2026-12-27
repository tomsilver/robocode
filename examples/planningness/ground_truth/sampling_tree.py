"""Geometric primitives for the two sampling planners."""

import math
import random

from navigation import ROBOT_RADIUS, ROOM, WaypointPolicy, steer


def edge_free(start, end, obstacles):
    """Test the whole straight segment against the room and inflated discs."""
    if not all(ROBOT_RADIUS <= v <= ROOM - ROBOT_RADIUS for v in (*start, *end)):
        return False
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = dx * dx + dy * dy
    for ox, oy, radius in obstacles:
        t = (
            ((ox - start[0]) * dx + (oy - start[1]) * dy) / length_sq
            if length_sq
            else 0
        )
        t = max(0.0, min(1.0, t))
        if (
            math.hypot(start[0] + t * dx - ox, start[1] + t * dy - oy)
            <= radius + ROBOT_RADIUS
        ):
            return False
    return True


def sample(rng):
    """Draw a point uniformly from the room available to the robot center."""
    low, high = ROBOT_RADIUS, ROOM - ROBOT_RADIUS
    return rng.uniform(low, high), rng.uniform(low, high)


def extend(nodes, parents, target, obstacles, step_size):
    """Advance the nearest node by at most one step. Return its new index or None."""
    index = min(range(len(nodes)), key=lambda i: math.dist(nodes[i], target))
    near = nodes[index]
    if near == target:
        return index
    if math.dist(near, target) <= step_size:
        new = target
    else:
        dx, dy = steer(near, target, step_size)
        new = near[0] + dx, near[1] + dy
    if new == near or not edge_free(near, new, obstacles):
        return None
    nodes.append(new)
    parents.append(index)
    return len(nodes) - 1


def branch(nodes, parents, index):
    """Waypoints from a tree's root to a particular node."""
    path = []
    while index >= 0:
        path.append(nodes[index])
        index = parents[index]
    return path[::-1]


class SamplingPolicy(WaypointPolicy):
    """Initialize a reproducible tree search from continuous observations."""

    iterations = 400
    seed = 7
    step_size = 0.25

    def plan(self, state):
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        start, goal = tuple(state["robot"]), tuple(state["goal"])
        obstacles = state["obstacles"]
        if not edge_free(start, start, obstacles) or not edge_free(
            goal, goal, obstacles
        ):
            return []
        if start == goal:
            return [start]
        return self.grow(start, goal, obstacles, random.Random(self.seed))

    def grow(self, start, goal, obstacles, rng):
        """Grow the search tree or trees and return the connected route."""
        raise NotImplementedError
