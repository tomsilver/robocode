"""RRT-Connect with alternating start and goal trees."""

from sampling_tree import SamplingPolicy, branch, extend, sample


class GeneratedApproach(SamplingPolicy):
    """Join the two parent chains when the trees meet at the same point."""

    def grow(self, start, goal, obstacles, rng):
        a, pa = [start], [-1]
        b, pb = [goal], [-1]
        for turn in range(self.iterations):
            target = sample(rng)
            i = extend(a, pa, target, obstacles, self.step_size)
            if i is not None:
                meeting = a[i]
                while True:
                    j = extend(b, pb, meeting, obstacles, self.step_size)
                    if j is None:
                        break
                    if b[j] == meeting:
                        first, second = branch(a, pa, i), branch(b, pb, j)
                        if turn % 2:
                            first, second = second, first
                        return first + list(reversed(second[:-1]))
            a, pa, b, pb = b, pb, a, pa
        return []
