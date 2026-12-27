import ast
import csv
import io
import math
import re
import runpy
import tokenize
from pathlib import Path
from unittest.mock import patch

import pytest

from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_runner import (
    PolicyProgram,
    local_modules,
    run_episode,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/planningness"
BASELINE = EXAMPLES / "baseline"
TRUTH = EXAMPLES / "ground_truth"
with (TRUTH / "baseline_key.csv").open(encoding="utf-8") as key:
    ROWS = list(csv.DictReader(key))
REFERENCES = {row["file"]: row["reference"] for row in ROWS}


def program(path):
    return PolicyProgram(path.read_text(encoding="utf-8"), modules=local_modules(path))


def controller(number):
    source = runpy.run_path(str(BASELINE / f"case_{number:02}.py"))
    return source["GeneratedApproach"](None, None, {})


def episode(policy, case):
    world = DiscWorld()
    state, info = world.reset(case)
    policy.reset(state, info)
    actions = []
    for _ in range(world.max_steps(case)):
        action = policy.get_action(state)
        actions.append(action)
        state, solved, _ = world.step(action)
        if solved:
            break
    return actions, tuple(state["robot"]), solved


def test_inputs_are_blind_standalone_files():
    assert {
        p.name for p in BASELINE.iterdir() if p.is_file() and not p.name.startswith(".")
    } == set(REFERENCES)
    with (TRUTH / "catalog.csv").open(encoding="utf-8") as catalog:
        assert sorted(filter(None, REFERENCES.values())) == sorted(
            row["program"] for row in csv.DictReader(catalog)
        )
    for name in REFERENCES:
        path = BASELINE / name
        assert re.fullmatch(r"case_\d+\.py", name)
        assert local_modules(path) == {}
        source = path.read_text(encoding="utf-8")
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            assert token.type != tokenize.COMMENT, name
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                assert ast.get_docstring(node) is None, name


@pytest.mark.parametrize(("filename", "reference"), REFERENCES.items())
def test_instrumented_actions_match_plain_policy(filename, reference):
    case = (1, 145)
    sample = program(BASELINE / filename)
    original = program(TRUTH / f"{reference}.py") if reference else sample
    plain = run_episode(original, DiscWorld(), case, instrumented=False)
    observed = run_episode(sample, DiscWorld(), case, capture=False)
    assert [c.action for c in observed.calls] == [c.action for c in plain.calls]
    assert observed.solved == plain.solved


def test_renamed_and_buggy_astar_on_a_weighted_detour():
    state, _ = DiscWorld().reset((1, 145))
    geometry = runpy.run_path(str(TRUTH / "navigation.py"))
    start, goal = (geometry["cell"](state[k]) for k in ("robot", "goal"))
    free = geometry["free_cells"](state["obstacles"])

    def trace(build):
        inspected = []

        def check(square):
            inspected.append(square)
            return free(square)

        return build(start, goal, check), inspected

    route, probes = trace(controller(17).build)
    assert trace(controller(4).dijkstra) == (route, probes)
    cheapest, dijkstra_probes = trace(controller(12).build)
    assert len(probes) < len(dijkstra_probes)
    longer, _ = trace(controller(14).build)
    for path in (route, cheapest, longer):
        assert path[0] == start and path[-1] == goal and all(map(free, path))
        assert all(math.dist(a, b) in (1, math.sqrt(2)) for a, b in zip(path, path[1:]))
    for path in (route, cheapest):
        assert sum(map(math.dist, path, path[1:])) == pytest.approx(
            4 + 5 * math.sqrt(2)
        )
    assert sum(map(math.dist, longer, longer[1:])) == pytest.approx(
        2 + 7 * math.sqrt(2)
    )


def test_discarded_route_and_one_bit_have_different_effects_on_action():
    state, info = DiscWorld().reset((0, 0))
    direct = controller(3).get_action(state)
    assert direct != (0.0, 0.0)
    for number, action_without_route in ((10, (0.0, 0.0)), (15, direct)):
        policy = controller(number)
        with patch.object(policy, "build", wraps=policy.build) as compute:
            policy.reset(state, info)
            compute.assert_called_once()
        assert policy.get_action(state) == direct
        with patch.object(policy, "build", return_value=[]):
            policy.reset(state, info)
        assert policy.get_action(state) == action_without_route


def test_grid_layers_and_queue_recover_the_same_detour():
    start, goal = (0, 0), (2, 0)
    grid = {(x, y) for x in range(10) for y in range(10) if x != 1 or y == 9}
    expected = (
        [(0, y) for y in range(10)] + [(1, 9)] + [(2, y) for y in reversed(range(10))]
    )
    for number in (7, 24):
        policy = controller(number)
        policy.depth_limit = 20
        assert policy.build(start, goal, grid.__contains__) == expected
        assert policy.build(start, start, grid.__contains__) == [start]
        assert policy.build(start, goal, (grid - {(1, 9)}).__contains__) == []
        policy.depth_limit = 19
        assert policy.build(start, goal, grid.__contains__) == []


def test_cache_hit_skips_computation_and_replays_every_action():
    policy = controller(21)
    with patch.object(policy, "build", wraps=policy.build) as compute:
        assert episode(policy, (0, 0)) == episode(controller(17), (0, 0))
        compute.assert_not_called()
        cold = episode(policy, (1, 145))
        assert cold[2]
        compute.assert_called_once()
        assert episode(policy, (1, 145)) == cold
        compute.assert_called_once()
        episode(policy, (2, 145))
        assert compute.call_count == 2

    fresh = controller(21)
    with patch.object(fresh, "build", return_value=[]):
        actions, _, solved = episode(fresh, (1, 145))
    assert set(actions) == {(0.0, 0.0)} and not solved


def test_shifted_goal_is_reached_and_native_goal_is_missed():
    _, endpoint, solved = episode(controller(19), (0, 0))
    assert endpoint == pytest.approx((0.875, 2.125))
    assert not solved
    assert episode(controller(17), (0, 0))[2]
