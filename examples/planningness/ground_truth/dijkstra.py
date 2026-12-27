"""Uniform-cost search with positive axial and diagonal edge costs."""

from grid_search import BestFirst


class GeneratedApproach(BestFirst):
    """Expand the cell with the cheapest known path from the start."""

    def priority(self, g, square, goal):
        return g
