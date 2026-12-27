"""BFS mutation that takes the newest frontier entry."""

from bfs import GeneratedApproach as BreadthFirst


class GeneratedApproach(BreadthFirst):
    """Keep BFS discovery and use LIFO selection."""

    @staticmethod
    def take(frontier):
        return frontier.pop()
