"""Goal-biased rapidly-exploring random tree."""

from sampling_tree import SamplingPolicy, branch, extend, sample


class GeneratedApproach(SamplingPolicy):
    """Grow one start-rooted tree until an extension reaches the goal."""

    goal_bias = 0.15

    def grow(self, start, goal, obstacles, rng):
        nodes, parents = [start], [-1]
        for _ in range(self.iterations):
            target = goal if rng.random() < self.goal_bias else sample(rng)
            index = extend(nodes, parents, target, obstacles, self.step_size)
            if index is not None and nodes[index] == goal:
                return branch(nodes, parents, index)
        return []
