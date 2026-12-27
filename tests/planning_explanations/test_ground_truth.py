"""Behavioral oracles for the navigation programs, independent of scorer output."""

import argparse
import csv
import importlib
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from robocode.planning_explanations.search.policy_cli import (
    add_policy_arguments,
    policy_sources,
)
from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_runner import (
    PolicyProgram,
    local_modules,
    run_episode,
)

FOLDER = Path(__file__).resolve().parents[2] / "examples/planningness/ground_truth"
with (FOLDER / "catalog.csv").open(encoding="utf-8") as catalog:
    PROGRAMS = [row["program"] for row in csv.DictReader(catalog)]


@pytest.fixture(autouse=True)
def sibling_imports(monkeypatch):
    """Direct imports resolve sibling modules just as the policy loader does."""
    monkeypatch.syspath_prepend(str(FOLDER))


def policy(name):
    """Instantiate a catalog entry with DiscWorld's constructor arguments."""
    return importlib.import_module(name).GeneratedApproach(None, None, {})


class BarrierWorld(DiscWorld):
    """One disc across a straight, horizontal start-to-goal route."""

    def reset(self, case):
        self.state = {
            "robot": [0.375, 1.125],
            "goal": [2.125, 1.125],
            "obstacles": [[1.125, 1.125, 0.24]],
        }
        return self.copy_state(self.state), {}


def walk(controller, world=None, case=(1, 0)):
    """Run an episode and record physical positions at each mode change."""
    world = BarrierWorld() if world is None else world
    state, info = world.reset(case)
    controller.reset(state, info)
    actions, transitions = [], []
    for _ in range(world.max_steps(case)):
        before = getattr(controller, "mode", None)
        action = controller.get_action(state)
        after = getattr(controller, "mode", None)
        if after != before:
            transitions.append((after, tuple(state["robot"])))
        actions.append(action)
        state, solved, _ = world.step(action)
        if solved:
            return True, actions, transitions
    return False, actions, transitions


@pytest.fixture(name="search")
def traced_search(monkeypatch):
    """Observe expansions at successor enumeration without annotating policies."""
    visits = []

    def counted(neighbors):
        def record(square, moves):
            visits.append(square)
            return neighbors(square, moves)

        return record

    for name in ("bfs", "bfs_no_visited", "iddfs", "grid_search"):
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "neighbors", counted(module.neighbors))

    def run(name, start, goal, cells, **settings):
        visits.clear()
        controller = policy(name)
        for key, value in settings.items():
            setattr(controller, key, value)
        path = controller.find_path(start, goal, cells.__contains__)
        return path, visits.copy()

    return run


def test_fifo_and_lifo(search):
    """The stack mutation takes the same deep branch as DFS on this grid."""
    grid = {(x, y) for x in range(4) for y in range(4)}
    args = (0, 0), (3, 2), grid
    shortest, fifo = search("bfs", *args)
    path, lifo = search("dfs", *args)
    assert len(set(fifo)) == len(fifo)
    assert list(map(sum, fifo)) == sorted(map(sum, fifo))
    assert lifo[:4] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert len(path) > len(shortest) == 6
    assert search("bfs_stack", *args) == (path, lifo)


@pytest.mark.parametrize("name", ["bfs", "dfs", "iddfs"])
def test_depth_dial_and_shallower_revisits(name, search):
    """A four-edge solution first becomes available at limit four."""
    # DFS first discovers a cell via the upper row. It needs the shorter
    # discovery's remaining depth to finish the four-edge bottom route.
    grid = {(x, y) for x in range(5) for y in range(2)}
    args = (0, 0), (4, 0), grid
    assert search(name, *args, depth_limit=3)[0] == []
    assert search(name, *args, depth_limit=4)[0] == [(x, 0) for x in range(5)]
    assert search(name, (0, 0), (0, 0), grid, depth_limit=0) == ([(0, 0)], [])


def test_iterative_deepening_passes(search):
    """Stop increasing the limit immediately after the first solution."""
    assert local_modules(FOLDER / "iddfs.py") == {}
    mod = importlib.import_module("iddfs")
    grid = {(x, 0) for x in range(5)}
    with patch.object(mod, "depth_first", wraps=mod.depth_first) as passes:
        path, visits = search("iddfs", (0, 0), (4, 0), grid, depth_limit=8)
    assert [call.args[-1] for call in passes.call_args_list] == list(range(5))
    assert visits.count((0, 0)) == 4  # The limit-zero pass has no successors.
    assert path == [(x, 0) for x in range(5)]


def test_weighted_routes_and_priority_mutations(search):
    """Each zero-term variant matches its counterpart on a weighted detour."""
    grid = {(x, y) for x in range(6) for y in range(6)} - {
        (3, 1),
        (3, 2),
        (3, 3),
        (4, 2),
    }
    args = (0, 0), (5, 3), grid
    cheapest, ucs = search("dijkstra", *args)
    shortest, astar = search("astar", *args)
    detour, greedy = search("greedy_best_first", *args)
    assert search("astar_zero_h", *args) == (cheapest, ucs)
    assert search("astar_zero_g", *args) == (detour, greedy)
    assert len(astar) < len(ucs)
    optimum = 4 + 2 * math.sqrt(2)
    for path in (cheapest, shortest):
        assert sum(map(math.dist, path, path[1:])) == pytest.approx(optimum)
    assert sum(map(math.dist, detour, detour[1:])) > optimum


def test_budget_counts_selections_including_root(search):
    """A generated adjacent goal requires another selection to yield a path."""
    args = (0, 0), (1, 0), {(0, 0), (1, 0)}
    for name in ("astar", "greedy_best_first", "dijkstra"):
        assert search(name, *args, budget=0) == ([], [])
        assert search(name, *args, budget=1) == ([], [(0, 0)])
        assert search(name, *args, budget=2)[0] == [(0, 0), (1, 0)]
    assert search("budget_one", *args) == ([], [(0, 0)])


def test_bfs_without_visited_solves_but_repeats_expansions(search):
    """A walk back to the start is queued before the goal is selected."""
    args = (0, 0), (3, 0), {(x, 0) for x in range(4)}
    ordinary, once = search("bfs", *args, depth_limit=4)
    repeated, many = search("bfs_no_visited", *args, depth_limit=4)
    assert repeated == ordinary == [(x, 0) for x in range(4)]
    assert once.count((0, 0)) == 1
    assert many.count((0, 0)) == 2
    assert search("bfs_no_visited", *args, depth_limit=2)[0] == []


def test_discarding_a_real_plan_breaks_its_effect_on_every_action():
    """Replacing a successful BFS detour leaves the full action history intact."""
    controller = policy("discarded_search")
    state, _ = BarrierWorld().reset((1, 0))
    plan = controller.plan(state)
    assert plan[-1] == tuple(state["goal"]) and any(p[1] != plan[0][1] for p in plan)
    assert walk(policy("bfs"))[0]
    with patch.object(controller, "plan", wraps=controller.plan) as planner:
        actual = walk(controller)
    planner.assert_called_once()
    assert actual == walk(policy("greedy_step"))
    assert not actual[0]
    with patch.object(controller, "plan", return_value=[(0.375, 2.125)]):
        assert walk(controller) == actual


def test_bug_controls_solve_the_blocked_route_by_different_leave_rules():
    """Bug1 revisits the hit point. Bug2 leaves on its first closer crossing."""
    hit, closest = (0.625, 1.125), (1.625, 1.125)
    solved1, actions1, phases1 = walk(policy("bug1"))
    solved2, actions2, phases2 = walk(policy("bug2"))
    assert solved1 and solved2 and not walk(policy("greedy_step"))[0]
    assert phases1 == [("survey", hit), ("return", hit), ("seek", closest)]
    assert phases2 == [("boundary", hit), ("seek", closest)]
    assert len(actions1) > len(actions2)


def test_bug_leave_points_differ_on_an_oblique_route():
    """Bug1's closest boundary cell falls off the original digital M-line."""
    # One seeded disc lies on the route from cell (1, 1) to (8, 8).
    exits = []
    for name in ("bug1", "bug2"):
        solved, _, phases = walk(policy(name), DiscWorld(), (1, 4))
        assert solved
        exits.append([position for mode, position in phases if mode == "seek"])
    assert exits == [[(0.875, 1.125)], [(0.875, 0.875)]]


def test_reactive_fields_and_reproducible_random_actions():
    """The field senses a nearby obstacle and the random control replays by seed."""
    state = {"robot": (1.0, 1.0), "goal": (2.0, 1.0), "obstacles": []}
    field, direct = policy("potential_field"), policy("greedy_step")
    assert field.get_action(state) == direct.get_action(state)
    state["obstacles"] = [(1.0, 1.2, 0.1)]
    assert field.get_action(state)[1] < 0 == direct.get_action(state)[1]
    random_policy = policy("random_policy")
    random_policy.reset(state, {})
    first = [random_policy.get_action(state) for _ in range(6)]
    random_policy.reset(state, {})
    assert [random_policy.get_action(state) for _ in first] == first
    assert len(set(first)) == len(first)


@pytest.mark.parametrize("name", ["rrt", "rrt_connect"])
def test_sampling_budgets_and_executable_paths(name):
    """Seeded completed paths can be followed using collision-free bounded steps."""
    state, _ = BarrierWorld().reset((1, 0))
    planner = policy(name)
    planner.iterations = 0
    assert planner.plan(state) == []
    planner.iterations = 400
    path = planner.plan(state)
    assert path == planner.plan(state)
    assert path[0] == tuple(state["robot"]) and path[-1] == tuple(state["goal"])
    edge_free = importlib.import_module("sampling_tree").edge_free
    assert not edge_free(path[0], path[-1], state["obstacles"])
    for a, b in zip(path, path[1:]):
        assert 0 < math.dist(a, b) <= planner.step_size + 1e-9
        assert edge_free(a, b, state["obstacles"])
    assert walk(planner)[0]
    planner.step_size = 0
    with pytest.raises(ValueError, match="step_size"):
        planner.plan(state)


def test_rrt_extends_the_nearest_node_only_on_a_free_edge():
    """A blocked edge leaves both the node and parent tables untouched."""
    extend = importlib.import_module("sampling_tree").extend
    nodes, parents = [(0.5, 0.5), (1.0, 0.5)], [-1, 0]
    target = (1.0, 1.0)
    assert extend(nodes, parents, target, [(1.0, 0.65, 0.04)], 0.25) is None
    assert len(nodes) == len(parents) == 2
    assert extend(nodes, parents, target, [], 0.25) == 2
    assert (nodes[2], parents[2]) == ((1.0, 0.75), 1)


def test_connect_alternates_and_advances_multiple_times_in_one_iteration():
    """A meeting on an odd turn still produces a start-to-goal path."""
    mod = importlib.import_module("rrt_connect")
    planner = policy("rrt_connect")
    planner.iterations = 2
    start, goal = (0.5, 0.5), (1.75, 0.5)
    state = {"robot": start, "goal": goal, "obstacles": [(0.5, 0.7, 0.06)]}
    # The first start-tree extension collides. The goal tree gets the next
    # sample, then the start tree must cover more than one extension to meet it.
    with patch.object(mod, "sample", side_effect=[(0.5, 1.0), (1.75, 0.75)]):
        with patch.object(mod, "extend", wraps=mod.extend) as extensions:
            path = planner.plan(state)
    roots = [call.args[0][0] for call in extensions.call_args_list]
    assert roots[:2] == [start, goal]
    assert len(roots[2:]) > 1 and set(roots[2:]) == {start}
    assert (path[0], path[-1]) == (start, goal) and path.count((1.75, 0.75)) == 1


@pytest.mark.parametrize("name", PROGRAMS)
def test_policy_loader_preserves_actions(name):
    """Every entry replays identically through the analyzer's instrumented loader."""
    entry = FOLDER / f"{name}.py"
    program = PolicyProgram(
        entry.read_text(encoding="utf-8"), modules=local_modules(entry)
    )
    plain = run_episode(program, BarrierWorld(), (1, 0), instrumented=False)
    observed = run_episode(program, BarrierWorld(), (1, 0), capture=False)
    assert [c.action for c in observed.calls] == [c.action for c in plain.calls]


def test_source_domain_selection():
    """Custom sources use KinDER by default and DiscWorld when selected."""
    parser = argparse.ArgumentParser()
    add_policy_arguments(parser)
    entry = FOLDER / "bug2.py"
    for flags, kind in (([], "kinder"), (["--domain", "disc"], "disc")):
        args = parser.parse_args(flags)
        args.source = entry
        assert policy_sources(args) == {
            "bug2": (entry.read_text(encoding="utf-8"), kind)
        }
