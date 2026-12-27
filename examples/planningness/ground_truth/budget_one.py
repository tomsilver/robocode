"""Uniform-cost search with just one non-stale selection."""

from dijkstra import GeneratedApproach as Dijkstra


class GeneratedApproach(Dijkstra):
    """Stop as soon as the start's selection consumes the budget."""

    budget = 1
