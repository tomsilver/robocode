"""Check 2 grid coordinates must come from the policy's use of geometry."""

import math
from pathlib import Path

import pytest

from robocode.planning_explanations.search.policy_discovery import (
    discover_policy,
    load_policy_bank,
    validate_policy,
)
from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_grid_coordinates import (
    GridInputSample,
)
from robocode.planning_explanations.search.policy_grounding import (
    ActionModel,
    GoalNodes,
    PhysicalState,
    PointGoalInput,
    Trajectory,
    check_environment,
)
from robocode.planning_explanations.search.policy_grounding_adapters import AffineGrid
from robocode.planning_explanations.search.policy_report import save_policy_report
from robocode.planning_explanations.search.policy_runner import (
    PolicyProgram,
    local_modules,
    run_episode,
)

GROUND_TRUTH = (
    Path(__file__).resolve().parents[2] / "examples/planningness/ground_truth"
)
DEV = ((1, 0), (3, 1), (5, 2))
HELD = ((3, 100),)


def grid_policy(name="astar", *, planner=None, navigation=None):
    """Load a catalog policy with controlled changes to its helper modules."""
    source = GROUND_TRUTH / f"{name}.py"
    modules = local_modules(source)
    for module, changes in (("grid_search", planner), ("navigation", navigation)):
        for before, after in changes or ():
            assert before in modules[module]
            modules[module] = modules[module].replace(before, after)
    return PolicyProgram(source.read_text(), modules=modules)


def selected(bank):
    """Get the selected worklist from a discovery run."""
    return next(
        (site, part) for site, part in bank.parts.items() if part.get("selected")
    )


def evidence(program, domain, bank):
    """Validate with a frozen mapping and read the selected explanation."""
    site, part = selected(bank)
    result = validate_policy(program, domain, bank)
    run = next(r for r in result["episodes"][0]["runs"] if r["site"] == site)
    return run["explanations"][part["selected"]]


class EdgeStart(DiscWorld):
    """Hold out a start exactly halfway between two cell centers."""

    position = (0.25, 0.375)

    def reset(self, case):
        state, info = super().reset(case)
        if case in HELD:
            state["robot"] = list(self.position)
            self.state["robot"] = state["robot"].copy()
        return state, {**info, "first_reset": True}


@pytest.mark.parametrize(
    ("name", "cells", "area"), [("astar", 6, 0.375), ("dijkstra", 84, 5.25)]
)
def test_unused_coordinate_helper_keeps_the_same_chart_and_verdict(
    tmp_path, name, cells, area
):
    """Adding a display helper preserves geometry, reported areas and actions."""
    before = "def find_path(self, start, goal, free):"
    after = (
        "def find_path(self, start, goal, free, "
        "display=lambda c: (10.0 + c[0], 10.0 + c[1])):"
    )
    held = ((3, 100), (15, 101), (20, 102))
    outcomes = []
    for variant, changes in (("original", []), ("display", [(before, after)])):
        program = grid_policy(name, planner=changes)
        domain = DiscWorld()
        bank = discover_policy(program, domain, DEV, held)
        path = tmp_path / f"{variant}.json"
        bank.save(path)
        frozen = load_policy_bank(path)
        site, part = selected(frozen)
        result = validate_policy(program, domain, frozen)
        verdict = result["grounding_validation"][site]["candidates"][part["selected"]]
        assert verdict["check1"] == verdict["check2"] == "supported"
        decisions = [
            ep["accounting"]["program"]["decisions"]
            for ep in bank.audit["development"] + result["episodes"]
        ]
        (first,) = decisions[0]
        assert (first["squares"], first["floor"]) == (cells, area)
        for rows in decisions:
            assert rows
            for decision in rows:
                assert decision["floor"] == decision["squares"] * 0.0625
        actions = [
            [
                c.action
                for c in run_episode(program, domain, case, instrumented=False).calls
            ]
            for case in held
        ]
        outcomes.append((part["grounding"]["rule"], decisions, actions))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    ("rounding", "expected"), [("upper", (1, 1)), ("even", (0, 1))]
)
def test_actual_search_input_determines_boundary_on_frozen_replay(
    tmp_path, rounding, expected
):
    """Exercise the exact same physical boundary under two policy definitions."""
    changes = []
    if rounding == "even":
        changes = [
            (f"math.floor(point[{i}] / WIDTH)", f"round(point[{i}] / WIDTH - 0.5)")
            for i in (0, 1)
        ]
        # Every probe must receive the original reset metadata, even if the
        # policy consumes it before the search starts.
        changes.append(
            (
                "        self.path = self.plan(state)",
                '        assert info.pop("first_reset")\n        self.path = self.plan(state)',
            )
        )
    program, domain = grid_policy(navigation=changes), EdgeStart()
    bank = discover_policy(program, domain, DEV, HELD)
    path = tmp_path / "frozen.json"
    bank.save(path)
    frozen = load_policy_bank(path)
    record = evidence(program, domain, frozen)
    env = record["environment"]
    assert (record["status"], env["status"]) == ("supported", "supported")
    assert tuple(env["root"]["mapped"]) == tuple(env["root"]["expected"]) == expected
    assert tuple(selected(frozen)[1]["grounding"]["rule"]["boundary"]) == (
        rounding,
        rounding,
    )


def test_disagreeing_stored_route_and_used_predicate_withhold_the_map():
    """Two contradictory uses of coordinates leave the chart undetermined."""
    program = grid_policy(
        navigation=[
            ("x, y = center(square)", "x, y = shifted(square)"),
            (
                "def free_cells(obstacles):",
                "def shifted(c):\n    x, y = center(c)\n    return x + 0.75, y\n\n"
                "def free_cells(obstacles):",
            ),
        ]
    )
    bank = discover_policy(program, DiscWorld(), DEV, HELD)
    _, part = selected(bank)
    assert part["grounding"]["rule"] == {
        "kind": "unavailable",
        "reason": "ambiguous_projection",
    }
    row = bank.audit["development"][0]["accounting"]["program"]
    assert row["squares_per_decision"]["min"] > 0
    assert row["floor_per_decision"] is None


def test_display_only_conversion_cannot_supply_a_missing_map():
    """Computing screen coordinates and discarding them supplies no physical anchor."""
    changes = [
        (
            'free = free_cells(state["obstacles"])',
            "free = lambda square: all(0 <= v < GRID_SIZE for v in square)",
        ),
        (
            'return [center(c) for c in cells] + [tuple(state["goal"])]',
            "display = [(c[0] + 10.0, c[1] + 10.0) for c in cells]\n        return []",
        ),
    ]
    bank = discover_policy(grid_policy(navigation=changes), DiscWorld(), DEV, HELD)
    _, part = selected(bank)
    assert part["grounding"]["rule"] == {
        "kind": "unavailable",
        "reason": "missing_projection",
    }
    for episode in bank.audit["development"]:
        row = episode["accounting"]["program"]
        assert row["squares_per_decision"]["min"] > 0
        assert row["floor_per_decision"] is None


def test_unknown_edge_only_withholds_comparisons_that_need_it():
    """Only an obligation that depends on the unknown tie needs to wait."""
    chart = AffineGrid((0, 0), ((1, 0), (0, 1)), ("unknown", "upper"))
    model = ActionModel(
        (0, 0),
        chart.project,
        GoalNodes([(1, 0)]),
        [(1, 0)],
        lambda action, src, dst: (src[0] + action[0], src[1] + action[1]) == dst,
    )
    path = Trajectory([PhysicalState((x, 0), False) for x in (0, 0.5, 1)], [(1, 0)] * 2)

    def check(root, goal):
        return check_environment(model, PointGoalInput(root, False, goal), [path])

    assert check((0, 0), (1, 0))["status"] == "supported"
    assert check((0.5, 0), (1, 0))["reason"] == "ambiguous_root_projection"
    assert check((0, 0), (0.5, 0))["reason"] == "ambiguous_target_projection"
    assert check((4.5, 0), (1, 0))["status"] == "rejected"
    assert check((0, 0), (4.5, 0))["status"] == "rejected"
    assert check((0.5, 0), (4.5, 0))["reason"] == "target_mismatch"
    assert (
        check_environment(model, PhysicalState((0.5, 0), False), [path])["reason"]
        == "goal_mismatch"
    )
    assert chart.project((math.nextafter(-0.5, 0), 0)) == (0, 0)
    assert chart.project((math.nextafter(-0.5, -1), 0)) == (-1, 0)


def test_unobserved_boundary_leaves_only_check_two_unresolved(tmp_path):
    """Report the competing cells when the domain cannot probe its planning input."""
    program, domain = grid_policy(), EdgeStart()
    domain.set_robot_xy = None
    bank = discover_policy(program, domain, DEV, HELD)
    site, part = selected(bank)
    assert part["grounding"]["rule"]["boundary"] == ("unknown", "unknown")
    validation = validate_policy(program, domain, bank)
    candidate = validation["grounding_validation"][site]["candidates"][part["selected"]]
    assert (candidate["check1"], candidate["check2"]) == ("supported", "unresolved")
    (decision,) = validation["episodes"][0]["accounting"]["program"]["decisions"]
    assert decision["floor"] == decision["squares"] * 0.0625
    save_policy_report(tmp_path, "border", program, bank, validation, None)
    assert "boundary shared by [[0, 1], [1, 1]]" in (tmp_path / "report.md").read_text()


def test_rotated_grid_learns_each_axis_separately():
    """Each grid axis has its own direction and boundary convention."""
    # Exchange the physical axes and reverse one. The second grid axis uses
    # nearest-even, while the first assigns each shared edge to its upper cell.
    changes = [
        (
            "return math.floor(point[0] / WIDTH), math.floor(point[1] / WIDTH)",
            "return math.floor(point[1] / WIDTH), round((2.375 - point[0]) / WIDTH)",
        ),
        (
            "return (square[0] + 0.5) * WIDTH, (square[1] + 0.5) * WIDTH",
            "return 2.375 - square[1] * WIDTH, (square[0] + 0.5) * WIDTH",
        ),
    ]
    program, domain = grid_policy(navigation=changes), EdgeStart()
    bank = discover_policy(program, domain, DEV, HELD)
    _, part = selected(bank)
    assert part["grounding"]["rule"]["boundary"] == ("upper", "even")
    env = evidence(program, domain, bank)["environment"]
    assert (env["status"], env["root"]["mapped"]) == ("supported", (1, 8))


def test_decimal_edge_replays_the_policy_conversion(tmp_path, monkeypatch):
    """The physical input can move by one float without changing the frozen bank."""

    class DecimalEdge(EdgeStart):
        """Optionally shift only the held-out search root one cell left."""

        wrong_root = False

        def reset(self, case):
            state, info = super().reset(case)
            if case in HELD:
                state["wrong_root"] = self.wrong_root
            return state, info

    changes = [
        ("GRID_SIZE = 10", "GRID_SIZE = 25"),
        (
            '        free = free_cells(state["obstacles"])',
            '        if state.get("wrong_root"):\n'
            "            start = (start[0] - 1, start[1])\n"
            '        free = free_cells(state["obstacles"])',
        ),
    ]
    program, domain = grid_policy(navigation=changes), DecimalEdge()
    bank = discover_policy(program, domain, DEV, HELD)
    path = tmp_path / "decimal.json"
    bank.save(path)
    frozen = load_policy_bank(path)

    def unexpected_probe(*_args):
        pytest.fail(
            "Held-out validation tried to probe the policy for its input mapping"
        )

    monkeypatch.setattr(GridInputSample, "roots_at", unexpected_probe)
    for x, cell in (
        (0.1, 1),
        (math.nextafter(0.1, -math.inf), 0),
        (math.nextafter(0.1, math.inf), 1),
    ):
        domain.position = (x, 0.35)
        result = evidence(program, domain, frozen)
        env = result["environment"]
        assert result["status"] == "supported"
        assert env["root"]["mapped"] == env["root"]["expected"] == (cell, 3)
        assert env["status"] == "supported"

    domain.position, domain.wrong_root = (0.1, 0.35), True
    env = evidence(program, domain, frozen)["environment"]
    assert (env["status"], env["reason"]) == ("rejected", "root_mismatch")
    assert (env["root"]["mapped"], env["root"]["expected"]) == ((1, 3), (0, 3))


def test_decimal_edge_without_a_bound_conversion_is_unresolved():
    """An unused computation can equal the root on every probe and still be unrelated."""
    pair = "math.floor(point[0] / WIDTH), math.floor(point[1] / WIDTH)"
    program = grid_policy(
        navigation=[
            ("GRID_SIZE = 10", "GRID_SIZE = 25"),
            (
                "return " + pair,
                "display = "
                + pair
                + "\n    return tuple(math.floor(v / WIDTH) for v in point)",
            ),
        ]
    )
    domain = EdgeStart()
    bank = discover_policy(program, domain, DEV, HELD)
    assert "input_readout" not in selected(bank)[1]["grounding"]["rule"]
    domain.position = (0.1, 0.35)
    result = evidence(program, domain, bank)
    assert result["status"] == "supported"
    env = result["environment"]
    assert (env["status"], env["reason"]) == ("unresolved", "ambiguous_root_projection")
    assert set(env["root"]["possible_cells"]) == {(0, 3), (1, 3)}

    domain.position = (0.12, 0.35)
    env = evidence(program, domain, bank)["environment"]
    assert (env["status"], env["root"]["mapped"]) == ("supported", (1, 3))


def test_saved_grid_without_fit_uncertainty_keeps_its_edge_convention():
    """Both generations of older frozen grid rules replay their original edge."""
    rule = {"origin": [0.125, 0.125], "axes": [[0.25, 0], [0, 0.25]]}
    point = (0.25, 0.375)
    assert AffineGrid.from_rule(rule).project(point) == (0, 1)
    rule["boundary"] = ["upper", "even"]
    assert AffineGrid.from_rule(rule).project(point) == (1, 1)


BFS_ROUTE = '        return [center(c) for c in cells] + [tuple(state["goal"])]'


def bfs_with_route(conversion, helper=""):
    """Substitute only the post-search output conversion in the catalog BFS."""
    source = GROUND_TRUTH / "bfs.py"
    modules = local_modules(source)
    nav = modules["navigation"]
    assert nav.count(BFS_ROUTE) == 1
    modules["navigation"] = nav.replace(BFS_ROUTE, conversion).replace(
        "def free_cells(", helper + "def free_cells("
    )
    return PolicyProgram(source.read_text(), modules=modules)


@pytest.mark.parametrize("shift", [False, True], ids=["aligned", "shifted"])
def test_bfs_waypoints_are_independent_of_the_weak_witness(tmp_path, shift):
    """Moving a conditional across the route conversion preserves both observations."""
    tail = ' + [tuple(state["goal"])]'
    condition = 'len(state["obstacles"]) > 5'
    inside = (
        f"        return [alternate(c) if {condition} else center(c) for c in cells]"
        + tail
    )
    outside = (
        f"        if {condition}:\n            return [alternate(c) for c in cells]"
        + tail
        + "\n"
        + BFS_ROUTE
    )
    # Only the held-out input exercises alternate().
    helper = (
        "def alternate(c):\n    x, y = center(c)\n    return "
        + ("x + WIDTH, y" if shift else "x, y")
        + "\n\n"
    )
    held = ((15, 101),)
    outcomes = []
    for label, conversion in (("inside", inside), ("outside", outside)):
        program = bfs_with_route(conversion, helper)
        domain = DiscWorld()
        bank = discover_policy(program, domain, DEV, held)
        folder = tmp_path / label
        bank.save(folder / "frozen.json")
        frozen = load_policy_bank(folder / "frozen.json")
        site, part = selected(frozen)
        result = validate_policy(program, domain, frozen)
        episode = result["episodes"][0]
        (run,) = (r for r in episode["runs"] if r["site"] == site)
        explanation = run["explanations"][part["selected"]]
        env = explanation["environment"]
        assert explanation["status"] == env["status"] == "supported"
        assert not env["missing_actions"]
        mapping = run["waypoint_mapping"]
        assert mapping["status"] == ("mismatch" if shift else "matched")
        observed_site = mapping["site"] if shift else mapping["sites"][0]
        development_site = part["grounding"]["rule"]["returned_path_readout"]
        assert (observed_site == development_site) == (label == "inside")
        assert episode["accounting"]["program"]["followed_plan_share"] == (
            0.0 if shift else 1.0
        )
        save_policy_report(folder, "bfs", program, frozen, result, None)
        if shift:
            assert mapping["cell"] == (1, 1)
            assert mapping["predicted"] == (0.375, 0.375)
            assert mapping["observed"] == (0.625, 0.375)
            for report in ("report.md", "report.html"):
                assert "Stored (0.625, 0.375) in path" in (folder / report).read_text()
            stationary = evidence(program, StationaryDisc(), frozen)["environment"]
            assert (stationary["status"], stationary["reason"]) == (
                "unresolved",
                "witness_budget",
            )
        trace = run_episode(program, domain, held[0], instrumented=False)
        outcomes.append(
            (
                trace.calls[0].plans_after,
                [c.action for c in trace.calls],
                env,
            )
        )
    assert outcomes[0] == outcomes[1]


class StationaryDisc(DiscWorld):
    """No simulator action displaces the robot."""

    def step(self, action):
        return self.copy_state(self.state), False, True


@pytest.mark.parametrize(
    "route", ['list(map(center, cells)) + [tuple(state["goal"])]', "[]"]
)
def test_only_the_frozen_waypoint_attribute_is_compared(route):
    """Development binds one cache across two branches. A display uses another cache."""
    program = bfs_with_route(
        '        if len(state["obstacles"]) > 5:\n'
        "            self.display = [(center(c)[0] + WIDTH, center(c)[1]) "
        "for c in cells]\n"
        f"            return {route}\n"
        '        if len(state["obstacles"]) == 1:\n'
        "    " + BFS_ROUTE + "\n" + BFS_ROUTE
    )
    domain = DiscWorld()
    bank = discover_policy(program, domain, DEV, ((15, 101),))
    site, part = selected(bank)
    assert part["grounding"]["rule"]["returned_path_attributes"] == ["path"]
    result = validate_policy(program, domain, bank)
    (run,) = (r for r in result["episodes"][0]["runs"] if r["site"] == site)
    assert run["explanations"][part["selected"]]["environment"]["status"] == "supported"
    if route == "[]":
        assert "waypoint_mapping" not in run
    else:
        assert run["waypoint_mapping"] == {
            "status": "unresolved",
            "attributes": ["path"],
        }
