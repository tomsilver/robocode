"""Paired Check 1 / Check 2 controls, including the six-position line world."""

import json
import random
import unittest
from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np

from robocode.planning_explanations.search.grid_engine import GridSearch, GridSpec
from robocode.planning_explanations.search.policy_discovery import (
    discover_policy,
    validate_policy,
)
from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_fixtures import _FOLLOW, _HEADER
from robocode.planning_explanations.search.policy_grounding import (
    ActionModel,
    GoalNodes,
    PhysicalState,
    PointGoalInput,
    Trajectory,
    check_environment,
    grounding_summary,
)
from robocode.planning_explanations.search.policy_grounding_adapters import (
    AffineGrid,
    EpisodeGrounding,
    returned_path_rule,
)
from robocode.planning_explanations.search.policy_runner import (
    CallRecord,
    PolicyProgram,
    SearchEdit,
    Session,
    run_episode,
)
from robocode.planning_explanations.search.policy_task_execution import (
    ControllerOutput,
    PostSearchOutput,
    controller_output,
    independent_grid,
    paired_rollout,
)
from robocode.planning_explanations.search.policy_verify import (
    GridExplanation,
    GridMapping,
    check_edit,
    compare_run,
    execute_edit,
)

# The 73e997f FIFO fixture expressed as a one-row grid so the current Check 1
# recorder can run it. Its three singleton frontiers and returned action are
# identical to the integer-node example. The extra cost table records unit edges.
FIFO = """
class GeneratedApproach:
    def get_action(self, state):
        root = (state["position"] // 2, 0)
        goal = (2, 0)
        def in_world(c):
            return c[1] == 0 and 0 <= c[0] < 6
        def in_pairs(c):
            return in_world(c) and c[0] < 3
        todo, parent, costs = [root], {root: None}, {root: 0.0}
        found = None
        while todo:
            x = todo.pop(0)
            if x[0] >= goal[0]:
                found = x
                break
            for dx in (-1, 1):
                y = (x[0] + dx, 0)
                if in_pairs(y) and y not in parent:
                    parent[y] = x
                    costs[y] = costs[x] + 1
                    todo.append(y)
        if found is None:
            return (0, 0)
        while parent[found] is not None and parent[found] != root:
            found = parent[found]
        return (found[0] - root[0], 0)
"""

# Asymmetric costs expose both moves to the existing proposer on development.
CLOSED_LOOP_FIFO = (
    FIFO.replace(
        "    def get_action",
        "    def __init__(self, *args): pass\n"
        "    def reset(self, state, info): self.unchanged = [(4.0, 0.0)]\n    def get_action",
    )
    .replace("for dx in (-1, 1)", "for dx in (1, -1)")
    .replace("costs[x] + 1", "costs[x] + (1 if dx > 0 else 2)")
)

MOVES = ((-1, 0), (1, 0))

# A rotated rectangular lattice. Another instance of the same predicate
# executes at each neighbor and discards its result.
PROBE_GEOMETRY = """
class Sensor:
    def __init__(self, shift):
        self.shift = shift
    def locate(self, index):
        return (2.125 - 0.25 * index[1] + self.shift, 0.125 + 0.5 * index[0])
    def other(self, index):
        return (0.25 * index[0], 0.5 * index[1])
    def permits(self, index):
        unused = self.other(index)
        key = index
        x, y = self.locate(key)
        return 0 <= x <= 2.5 and 0 <= y <= 2.5

def index_of(point):
    return (round((point[1] - 0.125) / 0.5), round((2.125 - point[0]) / 0.25))
"""

SHORT_WALK = """
from geometry import Sensor, index_of
class GeneratedApproach:
    def __init__(self, *args): pass
    def get_action(self, state): return (0.0, 0.0)
    def reset(self, state, info):
        root, target = index_of(state["robot"]), index_of(state["goal"])
        admits = Sensor(info.get("shift", 0.0)).permits
        unrelated = Sensor(20.0).permits
        pending = [(root,)]
        while pending:
            path = pending.pop(0)
            cur = path[-1]
            if cur == target:
                return list(path)
            if len(path) - 1 < 2:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nxt = (cur[0] + dx, cur[1] + dy)
                    unrelated(nxt)
                    if admits(nxt):
                        pending.append((*path, nxt))
        return []
"""

# This policy flips a coin between reachable docks. The environment's goal is
# position 4, so changing the chosen dock is observable in the native verdict.
DOCKS = """
import random

class GeneratedApproach:
    def __init__(self, *args):
        self.itinerary = []

    def reset(self, state, info):
        origin = (state["position"], 0)
        def legal(c): return c[1] == 0 and 0 <= c[0] <= 4
        box = {"work": [origin], "previous": {origin: None}, "length": {origin: 0.0}}
        previous, length = box["previous"], box["length"]
        while box["work"]:
            x = box["work"].pop(0)
            for dx in (1, -1):
                y = (x[0] + dx, 0)
                if legal(y) and y not in previous:
                    previous[y] = x
                    length[y] = length[x] + 1
                    box["work"].append(y)
        options = [c for c in ((2, 0), (4, 0)) if c in length]
        if not options:
            return
        dock = random.choice(options)
        leg = []
        cursor = dock
        while cursor is not None:
            leg.append(cursor)
            cursor = previous[cursor]
        self.itinerary = list(reversed(leg))
        self.itinerary.append((dock[0] + 0.1, 0.0))

    def get_action(self, state):
        return (int(bool(self.itinerary) and state["position"] < int(self.itinerary[-1][0])), 0)
"""


def physical(position):
    """The actual task labels positions 4 and 5 as goals."""
    return PhysicalState((position, 0), position >= 4)


def line_step(position, action):
    """Execute a primitive action in the physical six-position world."""
    end = position + action
    if action not in (-1, 0, 1) or not 0 <= end < 6:
        raise ValueError("Invalid line-world move")
    return end


def line_trials():
    """Enumerate and execute every legal unit translation."""
    return [
        Trajectory([physical(s), physical(line_step(s, a))], [(a,)])
        for s in range(6)
        for a in (-1, 1)
        if 0 <= s + a < 6
    ]


def line_grounding(block, paths, root=(0, 0), goal=(2, 0), free=None):
    """Interpret one line-search candidate against shared physical trajectories."""
    free = free or (lambda cell: cell[1] == 0 and 0 <= cell[0] < 6 // block)
    model = ActionModel(
        root,
        lambda point: (point[0] // block, 0),
        lambda node: node[0] >= goal[0],
        MOVES,
        lambda action, src, dst: free(src)
        and free(dst)
        and (src[0] + action[0], src[1]) == dst,
    )
    return check_environment(model, physical(0), paths)


def summarized(results, previous=None):
    """Report one candidate across one or more invocations and phases."""
    runs = [
        {
            "site": "loop",
            "explanations": {"h": {"status": "supported", "environment": result}},
        }
        for result in results
    ]
    return grounding_summary([{"runs": runs}], "loop", ["h"], previous)["candidates"]


class SixPositions(DiscWorld):
    """A closed-loop domain with a task predicate and a named Check 2 adapter."""

    name = "six_positions"
    task_target_point = None

    def reset(self, case):
        return self.reset_witness(case, 0)

    def reset_witness(self, _case, start):
        """Allow only the six physical positions as probe starts."""
        if start not in range(6):
            raise ValueError("Invalid line-world start")
        self.state = {"position": start}
        return self.state.copy(), {}

    def step(self, action):
        self.state["position"] = line_step(self.state["position"], action[0])
        return self.state.copy(), self.task_goal(self.state), False

    @staticmethod
    def robot_xy(state):
        return state["position"], 0

    @staticmethod
    def grounding_observation(state):
        """Expose the full symbolic observation."""
        return dict(state)

    @staticmethod
    def task_goal(state):
        return state["position"] >= 4

    @staticmethod
    def propose_grounding(_explanations, _runs):
        """Freeze the domain interpretation on development."""
        return {"kind": "domain", "name": "pairs-v1"}

    @staticmethod
    def grounding_model(rule, _explanation, engine):
        """Bind both recovered actions and the actual candidate goal."""
        assert rule["name"] == "pairs-v1"
        labels = {(1, 0): "right", (-1, 0): "left"}
        moves = {labels[offset]: offset for offset in engine.spec.offsets}

        def permits(action, src, dst):
            di, dj = moves[action]
            return dst == (src[0] + di, src[1] + dj) and engine.allows_move(src, di, dj)

        return ActionModel(
            engine.root,
            lambda state: (state["position"] // 2, 0),
            (lambda node: node == engine.goal) if engine.spec.needs_goal else None,
            tuple(moves),
            permits,
        )

    @staticmethod
    def grounding_output(_rule, explanation, run, _state):
        path = independent_grid(explanation, run).path()
        return (
            ControllerOutput(None, (path[1][0] - path[0][0], 0))
            if path and len(path) > 1
            else None
        )

    @staticmethod
    def max_steps(_case):
        return 4

    @staticmethod
    def witness_proposals(_case, interpretations):
        if not any(rule["name"] == "pairs-v1" for rule, _ in interpretations.values()):
            return
        yield 99, [(-1, 0)]  # The environment rejects this start.
        yield 3, [(-1, 0)] * 3


class GroundingTest(unittest.TestCase):
    """The same recorded computations under two environment interpretations."""

    def test_path_queues_and_selection_budgets_on_the_line_simulator(self):
        """Recover the same worklist ingredients with different code and dynamics."""
        walks = """
class GeneratedApproach:
    def __init__(self, *args): pass
    def get_action(self, state): return (1, 0)
    def reset(self, state, info):
        start = (state["position"], 0)
        target = (5, 0)
        def legal(cell):
            return 0 <= cell[0] < 6 and cell[1] == 0
        todo = [[start]]
        while todo:
            path = todo.pop(0)
            if path[-1] == target:
                return
            if len(path) - 1 < 3:
                for dx in (1, -1):
                    child = (path[-1][0] + dx, 0)
                    if legal(child):
                        todo.append(path + [child])
"""
        domain = SixPositions()
        for pop, order in (("pop(0)", "fifo"), ("pop()", "lifo")):
            program = PolicyProgram(walks.replace("pop(0)", pop))
            bank = discover_policy(
                program, domain, ((0, 0),), ((0, 100),), groundings={}
            )
            (part,) = [p for p in bank.parts.values() if p.get("selected")]
            self.assertEqual({e.spec.selection for e in part["explanations"]}, {order})
            (episode,) = validate_policy(program, domain, bank)["episodes"]
            row = episode["accounting"]["program"]
            self.assertEqual(
                (row["expansion_events"], row["N"], row["reexpansions"]), (4, 3, 1)
            )
        bounded = CLOSED_LOOP_FIFO.replace(
            "while todo:", "turns = 0\n        while todo and 1 > turns:"
        ).replace("x = todo.pop(0)", "x = todo.pop(0)\n            turns += 1")
        # End the action after the one root selection even if it queued children.
        program = PolicyProgram(bounded.replace("return (0, 0)", "return (1, 0)"))
        bank = discover_policy(program, domain, ((0, 0),), ((0, 100),), groundings={})
        (episode,) = validate_policy(program, domain, bank)["episodes"]
        supported = [r for r in episode["runs"] if r.get("selected")]
        self.assertTrue(supported)
        for run in supported:
            result = run["explanations"][run["selected"]]
            self.assertEqual(result["status"], "supported")
            self.assertEqual((result["selection_budget"], result["selections"]), (1, 1))
        # A counter charged for each neighbor inspected is a different guard.
        per_neighbor = bounded.replace("            turns += 1\n", "").replace(
            "for dx in (1, -1):", "for dx in (1, -1):\n                turns += 1"
        )
        bank = discover_policy(
            PolicyProgram(per_neighbor), domain, ((0, 0),), ((0, 100),), groundings={}
        )
        self.assertFalse(
            any(
                e.selection_guard
                for p in bank.parts.values()
                for e in p["explanations"]
            )
        )

    def test_model_projection_uses_the_bound_receiver_and_checks_held_out_values(self):
        class World(DiscWorld):
            shift = 0.0

            def reset(self, case):
                state, info = super().reset(case)
                return state, {**info, "shift": self.shift}

        domain = World()
        program = PolicyProgram(SHORT_WALK, modules={"geometry": PROBE_GEOMETRY})
        bank = discover_policy(program, domain, ((0, 0),), ((0, 100),))
        site, part = next((s, p) for s, p in bank.parts.items() if p.get("selected"))
        rule = part["grounding"]["rule"]
        self.assertEqual(list(rule["model_readouts"]), ["admits"])
        self.assertEqual(rule["origin"], (2.125, 0.125))
        self.assertEqual(rule["axes"], ((0.0, 0.5), (-0.25, 0.0)))
        self.assertFalse(part["plan_rules"])
        for offset, expected in ((0.0, "supported"), (0.01, "rejected")):
            domain.shift = offset
            result = validate_policy(program, domain, bank)
            candidate = result["grounding_validation"][site]["candidates"][
                part["selected"]
            ]
            self.assertEqual(
                (candidate["check1"], candidate["check2"]), ("supported", expected)
            )
            if offset:
                self.assertEqual(
                    result["grounding_validation"][site]["example"]["reason"],
                    "model_projection_mismatch",
                )

    def test_ambiguous_and_underdetermined_model_projections_are_withheld(self):
        variants = (
            # Both transforms now feed the obstacle test.
            (
                SHORT_WALK,
                PROBE_GEOMETRY.replace(
                    "return 0 <= x", "return unused[0] < 100 and 0 <= x"
                ),
                "ambiguous_projection",
            ),
            # A single row cannot establish the second axis.
            (
                SHORT_WALK,
                PROBE_GEOMETRY.replace(
                    "unused = self.other(index)",
                    "if index[1] != 7: return False\n        unused = self.other(index)",
                ),
                "missing_projection",
            ),
            # A nonlinear conversion disagrees with a single affine grid.
            (
                SHORT_WALK,
                PROBE_GEOMETRY.replace(
                    "0.5 * index[0])", "0.5 * index[0] + 0.01 * index[1] ** 2)"
                ),
                "missing_projection",
            ),
        )
        for source, geometry, reason in variants:
            with self.subTest(reason=reason, geometry=geometry):
                program = PolicyProgram(source, modules={"geometry": geometry})
                bank = discover_policy(program, DiscWorld(), ((0, 0),), ((0, 100),))
                (part,) = [p for p in bank.parts.values() if p.get("selected")]
                self.assertEqual(
                    part["grounding"]["rule"], {"kind": "unavailable", "reason": reason}
                )

    def test_returned_route_survives_only_unchanged_enclosing_returns(self):
        """Exercise forwarding, sibling calls and chart discovery on actual returns."""
        program = PolicyProgram("""
def produce(route):
    for _ in (0,):
        return route

def forward(route, mode):
    for _ in (0,):
        cells = produce(route)
        if mode == "sibling":
            cells = produce(cells)
        if mode == "mutate":
            cells[0] = tuple(list(cells[0]))
        if mode == "copy":
            cells = list(cells)
        return cells

def outer(route, mode):
    for _ in (0,):
        return forward(route, mode)

class GeneratedApproach:
    def reset(self, route, mode):
        cells = outer(route, mode)
        offset = 1.0 if mode == "shift" else 0.0
        self.path = [(x + offset, float(y)) for x, y in cells]
""")
        policy = program.policy_class()()

        def capture(mode, cells):
            session = Session()
            program.call(policy, "reset", (list(cells), mode), session)
            runs = [
                r
                for r in session.runs
                if program.sites[r.site]["function"] == "produce"
            ]
            return runs, [r for r in session.runs if r.capture.projected_paths]

        cells = [(0, 0), (1, 0), (1, 1)]
        (ordinary,), converted = capture("forward", cells)
        self.assertEqual(len(converted), 1)
        self.assertIs(converted[0], ordinary)
        (empty,), _ = capture("forward", [])
        self.assertFalse(empty.capture.returned_cell_path)
        rule = returned_path_rule([empty, ordinary])
        self.assertEqual(rule["origin"], (0.0, 0.0))
        self.assertEqual(rule["axes"], ((1.0, 0.0), (0.0, 1.0)))
        self.assertEqual(returned_path_rule([empty])["reason"], "missing_projection")
        (shifted,), _ = capture("shift", cells)
        self.assertEqual(
            returned_path_rule([ordinary, shifted])["reason"], "missing_projection"
        )
        for mode in ("sibling", "mutate", "copy"):
            with self.subTest(mode=mode):
                producers, converted = capture(mode, cells)
                self.assertTrue(all(r.capture.returned_cell_path for r in producers))
                self.assertTrue(all(not r.capture.projected_paths for r in producers))
                if mode != "copy":
                    self.assertFalse(converted)
                self.assertEqual(
                    returned_path_rule([ordinary, *producers])["reason"],
                    "missing_projection",
                )

    def test_returned_cells_reach_the_controller_only_through_their_own_readout(self):
        """Check the shared output rule and the separate action mediation evidence."""
        planner = """
def unwind(parents, cell):
    route = []
    while cell is not None:
        route.append(cell)
        cell = parents[cell]
    return route[::-1]

def search(root, target, reverse):
    todo, parents, costs = [root], {root: None}, {root: 0}
    def legal(c):
        return all(0 <= axis < 10 for axis in c)
    while todo:
        cur = todo.pop(-1 if reverse else 0)
        if cur == target:
            return unwind(parents, cur)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cur[0] + dx, cur[1] + dy)
            if legal(nxt) and nxt not in parents:
                costs[nxt], parents[nxt] = costs[cur] + 1, cur
                todo.append(nxt)
    return []
"""
        source = "from lattice import search\n" + _HEADER + _FOLLOW + """
    def reset(self, state, info):
        self.goal = tuple(state["goal"])
        root, target = [tuple(int(4*v) for v in p) for p in (state["robot"], self.goal)]
        cells = search(root, target, info.get("reverse", False))
        def render(c):
            return (0.125 + 0.25*c[0], 0.125 + 0.25*c[1])
        points = [render(c) for c in cells]
        self.path = points + [self.goal]

    def get_action(self, state):
        return self._follow(state)
"""

        class SwitchableWorld(DiscWorld):
            """Choose the frontier discipline through the episode input."""

            reverse = False

            def reset(self, case):
                state, info = super().reset(case)
                return state, {**info, "reverse": self.reverse}

        domain = SwitchableWorld()
        program = PolicyProgram(source, modules={"lattice": planner})
        bank = discover_policy(program, domain, ((0, 0),), ((0, 100),))
        site, part = next((s, p) for s, p in bank.parts.items() if p["selected"])
        rule = part["grounding"]["rule"]
        self.assertEqual(rule["origin"], (0.125, 0.125))
        self.assertEqual(rule["axes"], ((0.25, 0.0), (0.0, 0.25)))
        self.assertEqual(part["readout"], rule["returned_path_readout"])
        self.assertEqual(
            part["plan_rules"],
            [
                {
                    "attribute": "path",
                    "function": part["readout"],
                    "tail": 1,
                    "kept": "all",
                }
            ],
        )
        self.assertNotIn("returned_path_outputs", part["grounding"])
        held = validate_policy(program, domain, bank)
        summary = held["grounding_validation"][site]
        self.assertEqual(summary["check1_supported"], 1)
        self.assertEqual(summary["check2_supported"], 1)
        self.assertEqual(summary["example"]["missing_actions"], [])
        episode = held["episodes"][0]
        self.assertEqual(episode["accounting"]["program"]["followed_plan_share"], 1.0)
        (version,) = episode["versions"]
        (chain,) = version["chains"]
        self.assertEqual(chain["rule"], part["plan_rules"][0])
        self.assertEqual(chain["status"], "supported")
        probe = next(p for p in chain["probes"] if p["status"] == "supported")
        self.assertNotEqual(probe["predicted_plan"], chain["ordinary_plan"])
        self.assertEqual(probe["predicted_plan"], probe["observed_plan"])
        witness = probe["future"][-1]
        self.assertNotEqual(witness["observed_action"], witness["ordinary_action"])
        self.assertEqual(witness["predicted_action"], witness["observed_action"])
        self.assertEqual(witness["restored_action"], witness["ordinary_action"])

        # Turning off physical trials leaves the shared search-to-action test intact.
        no_trials = discover_policy(
            program, domain, ((0, 0),), ((0, 100),), groundings={}
        )
        use_only = validate_policy(program, domain, no_trials)
        self.assertEqual(use_only["grounding_validation"], {})
        self.assertEqual(use_only["episodes"][0]["versions"], episode["versions"])

        # A frozen rule for a route without the appended goal cannot read this cache.
        wrong_tail = {**part, "plan_rules": [{**chain["rule"], "tail": 0}]}
        held = validate_policy(
            program, domain, replace(bank, parts={**bank.parts, site: wrong_tail})
        )
        self.assertEqual(held["grounding_validation"][site]["check1_supported"], 1)
        self.assertEqual(held["grounding_validation"][site]["check2_supported"], 1)
        self.assertEqual(
            held["episodes"][0]["accounting"]["program"]["followed_plan_share"], 0.0
        )

        # A previously frozen Check-2-only slot still replays. Validation cannot
        # learn an attribution rule that wasn't in that bank.
        old = {
            **part,
            "plan_rules": [],
            "readout": "",
            "grounding": {**part["grounding"], "returned_path_outputs": ["path"]},
        }
        earlier = replace(bank, parts={**bank.parts, site: old})
        replay = validate_policy(program, domain, earlier)
        self.assertEqual(replay["grounding_validation"][site]["check2_supported"], 1)
        self.assertEqual(
            replay["episodes"][0]["accounting"]["program"]["followed_plan_share"], 0.0
        )

        # The same frozen FIFO candidate now fails Check 1 on this case.
        domain.reverse = True
        with patch.object(
            domain, "witness_proposals", wraps=domain.witness_proposals
        ) as trials:
            held = validate_policy(program, domain, bank)
            trials.assert_not_called()
        self.assertEqual(held["episodes"][0]["environment_trials"]["trajectories"], [])
        search_run = next(r for r in held["episodes"][0]["runs"] if r["site"] == site)
        for candidate in search_run["explanations"].values():
            self.assertEqual(candidate["status"], "rejected")
            self.assertNotIn("environment", candidate)

        # This controller independently constructs the same shortest waypoints. The
        # rendered search return is discarded even though the ordinary rollout solves.
        independent = """
        other = [(x, root[1]) for x in range(root[0], target[0] + 1)]
        other += [(target[0], y) for y in range(root[1] + 1, target[1] + 1)]
        self.path = [render(c) for c in other] + [self.goal]"""
        discarded = PolicyProgram(
            source.replace("        self.path = points + [self.goal]", independent),
            modules={"lattice": planner},
        )
        domain.reverse = False
        bank = discover_policy(discarded, domain, ((0, 0),), ((0, 100),))
        held = validate_policy(discarded, domain, bank)
        self.assertTrue(held["episodes"][0]["solved"])
        summary = held["grounding_validation"][site]
        self.assertEqual(summary["check1_supported"], 1)
        self.assertEqual(summary["check2_supported"], 1)
        self.assertEqual(summary["example"]["missing_actions"], [])
        self.assertEqual(
            held["episodes"][0]["accounting"]["program"]["followed_plan_share"], 0.0
        )

    def test_named_selector_can_consume_an_ordered_list_instead_of_a_grid(self):
        """One replay interface also accepts ranked alternatives from a named model."""
        source = """
import numpy as np
class GeneratedApproach:
    def __init__(self, *args): pass
    def reset(self, state, info): self.route = []
    def pick(self):
        offers = []
        for dock in (2, 4):
            offers.append(dock)
        x = offers[np.random.randint(len(offers))]
        self.route = [(0, 0), (1, 0), (x, 0)]
    def get_action(self, state):
        if not self.route:
            self.pick()
            del self.route[:2]
        return (int(state["position"] < self.route[-1][0]), 0)
"""

        @dataclass(frozen=True)
        class Offers:
            """The ordered options a named model predicts."""

            docks: tuple

            def install(self, values):
                """Replace the policy's live list of available docks."""
                same = tuple(values["offers"]) == self.docks
                values["offers"][:] = self.docks
                return same

            def endpoint(self, route):
                """Verify the full route emitted before tracking consumes its prefix."""
                if len(route) == 3 and route[-1][0] in self.docks:
                    return route[-1]
                return None

        class DockDomain(SixPositions):
            """Use an ordered list as the output representation."""

            @staticmethod
            def grounding_output(_rule, explanation, _run, _state):
                return PostSearchOutput("route", Offers(explanation))

        program, domain = PolicyProgram(source), DockDomain()
        site = next(
            s for s, v in program.sites.items() if v["source"] == "for dock in (2, 4):"
        )
        state = {"position": 0}
        part = {"grounding": {"rule": {"kind": "domain", "name": "offered-docks"}}}
        saved = np.random.get_state()
        for seed, original in ((0, 2), (1, 4)):
            case = (0, seed)
            call = run_episode(program, domain, case).calls[1]
            run = next(r for r in call.runs if r.site == site)
            self.assertEqual(call.plans_after["route"], ((float(original), 0.0),))
            for docks, expected in (((2, 4), original), ((2,), 2)):
                output = controller_output(
                    domain, part, call, run, state, None, (docks, None), False, None
                )
                replay = paired_rollout(
                    program,
                    domain,
                    case,
                    (1, site, 0),
                    output,
                    call.plans_after["route"],
                    state,
                    [],
                    lambda end: physical(end["position"]),
                )
                self.assertEqual(
                    replay["selection"]["candidate_endpoint"], (expected, 0)
                )
                self.assertEqual(replay["candidate"]["solved"], expected == 4)
                self.assertEqual(len(replay["replacement"]), 3)
        np.testing.assert_equal(np.random.get_state(), saved)

    def test_policy_reselects_a_dock_from_the_regenerated_tree(self):
        """The same seed yields a different chosen spot when a dock is unreachable."""
        domain, program = SixPositions(), PolicyProgram(DOCKS)
        site = next(
            s
            for s, info in program.sites.items()
            if info["source"] == 'while box["work"]:'
        )
        mapping = GridMapping(
            site,
            "origin",
            'box["work"]',
            'box["previous"]',
            'box["length"]',
            model="legal",
        )
        spec = GridSpec(
            goal_timing="none", selection="fifo", layout="states", relaxation="first"
        )
        explanation = GridExplanation(spec, mapping)
        chart = AffineGrid((0, 0), ((1, 0), (0, 1)))
        part = {"grounding": {"rule": {"kind": "affine-grid"}}}
        streams = random.getstate(), np.random.get_state()
        state = {"position": 0}

        def replay(case, candidate, original):
            return paired_rollout(
                program,
                domain,
                case,
                (0, site, 0),
                candidate,
                original,
                state,
                [],
                lambda end: physical(end["position"]),
            )

        for seed, dock in ((0, 4), (1, 2)):
            case = (0, seed)
            trace = run_episode(program, domain, case)
            call = trace.calls[0]
            run = next(r for r in call.runs if r.site == site)
            grid = independent_grid(explanation, run)
            output = controller_output(
                domain,
                part,
                call,
                run,
                state,
                None,
                (explanation, grid),
                seed == 0,
                chart,
            )
            self.assertIsNotNone(output)
            observed = call.plans_after["itinerary"]
            self.assertEqual(observed[-1], (dock + 0.1, 0))

            same = replay(case, output, observed)
            self.assertEqual(same["selection"]["candidate_endpoint"], (dock, 0))
            self.assertTrue(same["selection"]["same_ordered_search_result"])
            self.assertTrue(same["selection"]["same_waypoint"])
            self.assertEqual(same["candidate"]["solved"], dock == 4)
            self.assertEqual(same["substitutions"], 1)
            if seed == 0:
                # Independently search a shorter line. The seed, policy, and physical
                # task stay fixed. Its selector can now choose only the nearer dock.
                smaller = GridSearch(
                    spec, grid.root, None, lambda c: c[1] == 0 and 0 <= c[0] <= 2
                )
                while smaller.phase != "done":
                    smaller.step()
                changed = replace(
                    output.result,
                    parents=tuple(smaller.observed_parents().items()),
                    costs=tuple(smaller.costs.items()),
                )
                other = replay(case, replace(output, result=changed), observed)
                self.assertFalse(other["selection"]["same_ordered_search_result"])
                self.assertFalse(other["selection"]["same_waypoint"])
                self.assertEqual(other["selection"]["ordinary_waypoint"], (4.1, 0))
                self.assertEqual(other["selection"]["candidate_waypoint"], (2.1, 0))
                self.assertEqual(other["candidate"]["observation"], (2, 0))
                self.assertFalse(other["candidate"]["solved"])
                with self.assertRaisesRegex(ValueError, "did not reproduce"):
                    replay(case, output, ((2.1, 0),))
                empty = replace(
                    changed, costs=(((0, 0), 0.0),), parents=(((0, 0), None),)
                )
                with self.assertRaisesRegex(ValueError, "did not produce a route"):
                    replay(case, replace(output, result=empty), observed)

        self.assertEqual(part["grounding"]["post_search_outputs"], ["itinerary"])
        self.assertEqual(random.getstate(), streams[0])
        np.testing.assert_equal(np.random.get_state(), streams[1])

    def test_fifo_equal_outputs_can_have_different_goal_predicates(self):
        """One execution, the same three clear edits, two physical interpretations."""
        program = PolicyProgram(FIFO)
        policy = program.policy_class(True)()
        state = {"position": 0}
        session = Session(capture=True)
        action = program.call(policy, "get_action", (state,), session)
        self.assertEqual(action, (1, 0))
        self.assertEqual(program.policy_class(False)().get_action(state), action)
        call = CallRecord(1, "get_action", session.runs, {}, {}, action)
        run = next(
            r for r in call.runs if program.sites[r.site]["source"] == "while todo:"
        )
        self.assertEqual(run.visits, 3)
        # Both candidates receive exactly the same edited Python executions.
        edits = []
        for visit in range(run.visits):
            edit = SearchEdit(run.site, run.ordinal, visit, "clear", "todo")
            execution = execute_edit(
                program, call, (policy, state, ()), edit, DiscWorld()
            )
            output = program.call(
                policy, "get_action", (state,), Session(capture=True, edit=edit)
            )
            self.assertEqual(output, (0, 0))
            edits.append((edit, execution))
        paths = line_trials()
        records = {}
        for block, model in ((2, "in_pairs"), (1, "in_world")):
            h = GridExplanation(
                GridSpec(
                    selection="fifo",
                    layout="states",
                    relaxation="first",
                    neighborhood=0,
                    moves=((-1, 0, 1.0), (1, 0, 1.0)),
                ),
                GridMapping(run.site, "root", "todo", "parent", "costs", "goal", model),
            )
            result, tree = compare_run(h, run)
            self.assertEqual(result["status"], "supported")
            self.assertEqual(result["features"]["M"], 1)
            for edit, execution in edits:
                evidence = check_edit(h, execution, edit, tree.result())
                self.assertTrue(evidence["passed"], evidence)
                self.assertTrue(evidence["observed_action_changed"])
                self.assertTrue(evidence["predicted_result_changed"])
            result["environment"] = line_grounding(
                block,
                paths,
                tree.root,
                tree.goal,
                tree.free,
            )
            records[block] = result
        summary = grounding_summary(
            [{"runs": [{"site": run.site, "explanations": records}]}], run.site, records
        )
        self.assertEqual(
            (summary["check1_supported"], summary["combined_supported"]), (2, 1)
        )
        self.assertEqual(summary["candidates"][1]["combined"], "rejected")
        grouped = records[2]["environment"]
        self.assertEqual(grouped["status"], "supported")
        self.assertEqual(grouped["attributed_policy_work"], 0)
        self.assertGreater(grouped["goal"]["checked"], 0)
        for w in grouped["witnesses"]:
            pos = w["states"][0]["observation"][0]
            for (action,), end in zip(w["controls"], w["states"][1:], strict=True):
                pos = line_step(pos, action)
                self.assertEqual(pos, end["observation"][0])
        self.assertEqual(
            {
                w["action"]: [s["observation"][0] for s in w["states"]]
                for w in grouped["witnesses"]
            },
            {(-1, 0): [2, 1], (1, 0): [1, 2]},
        )
        mismatch = records[1]["environment"]["goal"]["counterexample"]
        self.assertEqual(mismatch["mapped"], (2, 0))
        self.assertTrue(mismatch["abstract"])
        self.assertFalse(mismatch["task"])

    def test_missing_evidence_and_root_counterexample(self):
        """A wrong root refutes a candidate. Incomplete probes leave it open."""
        paths = line_trials()
        self.assertEqual(line_grounding(2, paths, (1, 0))["reason"], "root_mismatch")
        right_only = [p for p in paths if p.controls == [(1,)]]
        missing = line_grounding(2, right_only)
        self.assertEqual(
            (missing["status"], missing["reason"], missing["missing_actions"]),
            ("unresolved", "witness_budget", [(-1, 0)]),
        )
        blocked = line_grounding(2, paths, free=lambda cell: cell[0] == 0)
        self.assertEqual(blocked["missing_actions"], list(MOVES))
        self.assertFalse(blocked["witnesses"])

    def test_witnesses_pool_across_runs_and_frozen_phases(self):
        """Separate witnesses may jointly establish the frozen candidate."""
        # Only non-goal states occur. Each direction is witnessed in a different run.
        left = line_grounding(2, [Trajectory([physical(2), physical(1)], [(-1,)])])
        right = line_grounding(2, [Trajectory([physical(1), physical(2)], [(1,)])])
        self.assertFalse(
            any(state["goal"] for w in left["witnesses"] for state in w["states"])
        )
        self.assertEqual(left["status"], right["status"])
        self.assertEqual(left["status"], "unresolved")
        self.assertEqual(summarized([left, right])["h"]["combined"], "supported")
        frozen = json.loads(json.dumps(summarized([left])))
        combined = summarized([right], frozen)["h"]
        self.assertEqual(
            (combined["check2"], combined["combined"]), ("unresolved", "supported")
        )
        self.assertFalse(combined["coverage"]["missing_actions"])
        self.assertEqual(len(combined["coverage"]["certificates"]), 2)
        self.assertEqual(frozen["h"]["coverage"]["missing_actions"], [[1, 0]])
        # A phase with no invocation supplies no local verdict or new evidence.
        absent = summarized([], summarized([left, right]))["h"]
        self.assertEqual(
            (absent["check2"], absent["combined"]), ("not_executed", "supported")
        )

    def test_only_invocations_that_pass_check_one_enter_check_two(self):
        fail = {"site": "loop", "explanations": {"h": {"status": "rejected"}}}
        passed = {
            "site": "loop",
            "explanations": {
                "h": {
                    "status": "supported",
                    "environment": line_grounding(2, line_trials()),
                }
            },
        }

        def results(*runs):
            return grounding_summary([{"runs": runs}], "loop", ["h"])["candidates"]["h"]

        self.assertEqual(results(fail)["check2"], "not_executed")
        mixed = results(fail, passed)
        self.assertEqual(
            (mixed["check2"], mixed["combined"]), ("supported", "rejected")
        )

    def test_development_counterexample_survives_held_out_agreement(self):
        """A later agreement cannot erase a recorded disagreement."""
        right = line_grounding(2, line_trials())
        for wrong in (
            line_grounding(2, line_trials(), goal=(1, 0)),
            line_grounding(2, [], root=(1, 0)),
        ):
            result = summarized([right], summarized([wrong]))["h"]
            self.assertEqual(
                (result["check1"], result["check2"], result["combined"]),
                ("supported", "supported", "rejected"),
            )

    def test_named_action_with_only_a_multistep_detour_from_another_start(self):
        """A symbolic action can require a detour from a state away from the root."""

        # These are symbolic states. No adjacent pair realizes "deliver".
        def state(label):
            return PhysicalState({"place": label}, False)

        model = ActionModel(
            "home",
            lambda obs: obs["place"],
            lambda node: node == "goal",
            ["deliver"],
            lambda a, src, dst: (a, src, dst) == ("deliver", "store", "customer"),
        )
        transitions = {
            ("store", "turn"): "junction",
            ("junction", "advance"): "customer",
        }
        controls = ["turn", "advance"]
        states = [state("store")]
        for control in controls:
            states.append(state(transitions[states[-1].observation["place"], control]))
        path = Trajectory(states, controls, "route")
        result = check_environment(model, state("home"), [path])
        self.assertEqual(result["status"], "supported")
        self.assertEqual(len(result["witnesses"]), 1)
        witness = result["witnesses"][0]
        self.assertEqual(witness["abstract_endpoints"], ["store", "customer"])
        self.assertEqual(witness["controls"], ["turn", "advance"])
        # Endpoints from different rollouts cannot be spliced into a witness.
        split = [Trajectory(path.states[:2], ["turn"]), Trajectory(path.states[2:], [])]
        self.assertEqual(
            check_environment(model, state("home"), split)["status"], "unresolved"
        )

    def test_grid_move_table_and_corner_rule_define_actions(self):
        """A blocked corner and a two-cell action both keep their Check 1 meanings."""
        domain = DiscWorld()
        state = {"robot": (0, 0), "goal": [3, 3], "obstacles": []}
        collected = EpisodeGrounding(domain)
        # Three successive primitive moves in a miniature lattice simulator.
        controls = [(1, 0), (1, 0), (-1, 1)]
        nodes = [(0, 0)]
        for dx, dy in controls:
            x, y = nodes[-1]
            nodes.append((x + dx, y + dy))
        collected.paths = [
            Trajectory([PhysicalState(n, False) for n in nodes], controls)
        ]
        moves = ((1, 1, 1.0), (2, 0, 2.0))
        engines = {
            rule: (
                None,
                GridSearch(
                    GridSpec(model="own", neighborhood=0, moves=moves, corners=rule),
                    (0, 0),
                    (3, 3),
                    lambda c: c != (0, 1),
                ),
            )
            for rule in ("cut", "no_cut")
        }
        chart = {"kind": "affine-grid", "origin": (0, 0), "axes": ((1, 0), (0, 1))}
        collected.capture_input(state)
        # A later policy or simulator mutation cannot change the measured input.
        state["robot"] = (3, 3)
        state["goal"][0] = 4
        results = collected.check(chart, engines)
        self.assertEqual(results["cut"]["goal"]["point"], (3, 3))
        self.assertEqual(results["cut"]["missing_actions"], [])
        self.assertEqual(results["cut"]["status"], "supported")
        self.assertEqual(results["no_cut"]["missing_actions"], [(1, 1)])
        (jump,) = [w for w in results["no_cut"]["witnesses"] if w["action"] == (2, 0)]
        self.assertEqual(jump["controls"], controls[:2])

    def test_directed_probes_follow_the_chart_and_require_physical_motion(self):
        """A rotated move takes several controls. A blocked move stays missing."""

        class VerticalWorld(DiscWorld):
            """The actuator can move only in the physical y direction."""

            def reset(self, case):
                self.state = {"robot": [1.0, 1.0], "goal": [2.0, 2.0], "obstacles": []}
                return self.copy_state(self.state), {}

            def step(self, action):
                return super().step((0, action[1]))

            @staticmethod
            def witness_proposals(_case, _interpretations):
                return ()

        domain, case = VerticalWorld(), (0, 100)
        collected = EpisodeGrounding(domain)
        state, _ = domain.reset(case)
        collected.capture_input(state)
        collected.observe(state, None)
        spec = GridSpec(
            model="open",
            goal_timing="none",
            neighborhood=0,
            moves=((2, 0, 1), (0, 1, 1)),
        )
        exp = GridExplanation(
            spec, GridMapping("loop", "root", "todo", "parents", "costs")
        )
        rule = {
            "kind": "affine-grid",
            "origin": (1.0, 1.0),
            "axes": ((0, 0.25), (-0.25, 0)),
        }
        candidates = {exp.identifier: (exp, GridSearch(spec, (0, 0)))}
        evidence = collected.check(rule, candidates, defer_witnesses=True)[
            exp.identifier
        ]
        collected.eligible["loop"] = {exp.identifier}
        collected.finish_witnesses(
            case,
            {
                "loop": {
                    "explanations": [exp],
                    "status": "search",
                    "grounding": {"rule": rule},
                }
            },
        )
        self.assertEqual(evidence["missing_actions"], [(0, 1)])
        (witness,) = evidence["witnesses"]
        self.assertEqual(witness["action"], (2, 0))
        self.assertEqual(witness["abstract_endpoints"], [(0, 0), (2, 0)])
        self.assertGreater(len(witness["controls"]), 1)
        self.assertTrue(all(x == 0 and y > 0 for x, y in witness["controls"]))
        self.assertEqual(evidence["attributed_policy_work"], 0)

    def test_followup_probes_replay_the_originating_trial_and_can_be_extended(self):
        """Only an intermediate cell of a nondefault trial can lead to both moves."""
        token = {"entrance": 2}

        class SideEntrance(DiscWorld):
            def reset(self, case):
                self.state = {
                    "robot": [0.375, 0.375],
                    "goal": [1.375, 0.875],
                    "obstacles": [],
                }
                return self.copy_state(self.state), {}

            def reset_witness(self, case, start):
                if start != token:
                    raise ValueError("Unknown entrance")
                self.reset(case)
                self.state["robot"] = [0.875, 0.625]
                return self.copy_state(self.state), {}

            @staticmethod
            def witness_proposals(_case, _interpretations):
                yield token, [(0.035, 0.0)] * 12

        domain, case = SideEntrance(), (0, 100)
        collected = EpisodeGrounding(domain)
        state, _ = domain.reset(case)
        collected.capture_input(state)
        collected.observe(state, None)
        rule = {
            "kind": "affine-grid",
            "origin": (0.375, 0.375),
            "axes": ((0.25, 0), (0, 0.25)),
        }
        spec = GridSpec(model="own", neighborhood=0, moves=((1, 0, 1.0), (0, 1, 1.0)))
        exp = GridExplanation(
            spec, GridMapping("loop", "root", "todo", "parent", "cost", "goal", "free")
        )
        # The proposed trial crosses (3, 1). Up is legal there. Right becomes
        # legal only at (3, 2), which only the first directed probe reaches.
        free = {(0, 0), (3, 1), (3, 2), (4, 2)}
        engine = GridSearch(spec, (0, 0), (4, 2), free.__contains__)
        record = collected.check(
            rule, {exp.identifier: (exp, engine)}, defer_witnesses=True, site="loop"
        )[exp.identifier]
        collected.finish_witnesses(
            case,
            {
                "loop": {
                    "explanations": [exp],
                    "status": "search",
                    "grounding": {"rule": rule},
                }
            },
        )

        self.assertEqual(record["status"], "supported", record)
        self.assertEqual(record["attributed_policy_work"], 0)
        by_action = {w["action"]: w for w in record["witnesses"]}
        up, right = by_action[(0, 1)], by_action[(1, 0)]
        self.assertEqual(up["abstract_endpoints"], [(3, 1), (3, 2)])
        self.assertEqual(right["abstract_endpoints"], [(3, 2), (4, 2)])
        self.assertNotEqual(up["trajectory"], right["trajectory"])
        trials = {p["source"]: p for p in collected.manifest()["trajectories"]}
        for witness in (up, right):
            trial = trials[witness["trajectory"]]
            self.assertEqual(trial["reset_token"], token)
            state, _ = domain.reset_witness(case, trial["reset_token"])
            observations = [tuple(state["robot"])]
            for control in trial["controls"]:
                state, _, _ = domain.step(control)
                observations.append(tuple(state["robot"]))
            first, last = witness["interval"]
            self.assertEqual(
                observations[first : last + 1],
                [tuple(s["observation"]) for s in witness["states"]],
            )

    def test_an_empty_path_cannot_witness_a_self_loop(self):
        """One real control can witness a self-loop, zero controls cannot."""
        state = physical(0)
        model = ActionModel(
            "home",
            lambda _: "home",
            lambda _: False,
            ["wait"],
            lambda _, src, dst: src == dst,
        )
        for controls, verdict in (([], "unresolved"), (["idle"], "supported")):
            path = Trajectory([state] * (len(controls) + 1), controls)
            self.assertEqual(
                check_environment(model, state, [path])["status"],
                verdict,
            )

    def test_closed_loop_custom_domain_and_nonroot_witness_with_zero_effort(self):
        """Run discovery, replay, and held-out accounting with a domain adapter."""
        program, domain = PolicyProgram(CLOSED_LOOP_FIFO), SixPositions()
        cases = (((0, 0),), ((0, 100),))
        bank = discover_policy(program, domain, *cases)
        plain = discover_policy(program, domain, *cases, groundings={})
        self.assertEqual(
            bank.audit["development"][0]["accounting"],
            plain.audit["development"][0]["accounting"],
        )
        validation = validate_policy(program, domain, bank)
        ordinary = validate_policy(program, domain, plain)
        self.assertEqual(
            validation["episodes"][0]["accounting"],
            ordinary["episodes"][0]["accounting"],
        )
        site = next(s for s, p in bank.parts.items() if p["status"] == "search")
        self.assertGreater(
            validation["grounding_validation"][site]["combined_supported"], 0
        )
        run = next(r for r in validation["episodes"][0]["runs"] if r["site"] == site)
        evidence = next(iter(run["explanations"].values()))["environment"]
        self.assertEqual(evidence["root"]["physical"]["observation"], {"position": 0})
        left = next(w for w in evidence["witnesses"] if w["action"] == "left")
        self.assertEqual(left["trajectory"], "probe 1")
        self.assertGreater(left["states"][0]["observation"]["position"], 0)
        trials = validation["episodes"][0]["environment_trials"]
        self.assertIn("Invalid line-world start", trials["probe_errors"][0])
        self.assertEqual(trials["attributed_policy_work"], 0)

    def test_check_two_needs_no_controller_binding_and_rejects_retired_banks(self):
        class UndeliveredPlan(SixPositions):
            @staticmethod
            def grounding_output(*_args):
                raise AssertionError(
                    "Action witnessing must be independent of plan delivery"
                )

        program, domain = PolicyProgram(CLOSED_LOOP_FIFO), UndeliveredPlan()
        bank = discover_policy(program, domain, ((0, 0),), ((0, 100),))
        site = next(s for s, p in bank.parts.items() if p["status"] == "search")
        summary = validate_policy(program, domain, bank)["grounding_validation"][site]
        self.assertGreater(summary["combined_supported"], 0)
        with patch.object(domain, "task_target_point", lambda state: (4, 0)):
            with self.assertRaisesRegex(ValueError, "different physical domain"):
                validate_policy(program, domain, bank)
        for protocol in (
            "weak-action-witness-v1",
            "ordered-route-feasibility-v1",
            "paired-task-success-v4",
        ):
            bank.parts[site]["grounding"]["protocol"] = protocol
            with self.assertRaisesRegex(ValueError, "Rerun discovery"):
                validate_policy(program, domain, bank)

    def test_grid_grounding_can_refute_a_successful_policy(self):
        """The candidate's chart supplies the actual waypoints used in the replay."""

        class WaypointWorld(SixPositions):
            grounding_observation = staticmethod(SixPositions.robot_xy)

            @staticmethod
            def witness_proposals(_case, _interpretations):
                yield 3, [(-1, 0)] * 3

        source = (
            FIFO[: FIFO.index("        while parent[found]")]
            .replace(
                "    def get_action(self, state):",
                "    def __init__(self, *args): pass\n"
                "    def reset(self, state, info): self.route = []; self.planned = False\n"
                "    def search(self, state):\n"
                "        def point(cell): return 2.0 * cell[0], float(cell[1])",
            )
            .replace("for dx in (-1, 1)", "for dx in (1, -1)")
            .replace("costs[x] + 1", "costs[x] + (1 if dx > 0 else 2)")
            + """
        route = []
        while parent[found] is not None:
            route.append(point(found))
            found = parent[found]
        return route[::-1]

    def get_action(self, state):
        if not self.planned:
            self.route = self.search(state)
            self.planned = True
        while self.route and self.route[0][0] == state["position"]:
            self.route.pop(0)
        return (int(bool(self.route)), 0)
"""
        )
        program, domain = PolicyProgram(source), WaypointWorld()
        site = next(k for k, v in program.sites.items() if v["source"] == "while todo:")
        # The built-in 4/8-direction candidates have unwitnessed vertical moves
        # in this one-dimensional world, even when both goal runs succeed.
        for scale in (2, 1):
            rule = {
                "kind": "affine-grid",
                "origin": [0, 0],
                "axes": [[scale, 0], [0, 1]],
                # At scale 2, position 3 is the tie between cells 1 and 2.
                "boundary": ["even", "even"],
            }
            bank = discover_policy(
                program, domain, ((0, 0),), ((0, 100),), groundings={site: rule}
            )
            validation = validate_policy(program, domain, bank)
            summary = validation["grounding_validation"][site]
            self.assertTrue(summary["candidates"])
            self.assertEqual(
                {e["combined"] for e in summary["candidates"].values()}, {"rejected"}
            )
            record = summary["example"]
            self.assertTrue(validation["episodes"][0]["solved"])
            self.assertEqual(record["reason"], "goal_mismatch")
            self.assertNotEqual(
                record["goal"]["counterexample"]["abstract"],
                record["goal"]["counterexample"]["task"],
            )

    def test_each_action_can_have_its_own_multistep_witness(self):
        projection = {"A": "F", "B": "X", "C": "D", "C with a key": "D", "E": "G"}
        edges = {"cross": ("F", "D"), "unlock": ("D", "G")}
        model = ActionModel(
            "F",
            projection.__getitem__,
            lambda node: node == "goal",
            tuple(edges),
            lambda action, src, dst: edges[action] == (src, dst),
        )

        def trajectory(name, states):
            return Trajectory(
                [PhysicalState(s, False) for s in states],
                ["move"] * (len(states) - 1),
                name,
            )

        crossing = trajectory("hall", ["A", "B", "C"])
        unlocking = trajectory("door", ["C with a key", "E"])
        entry = crossing.states[0]
        result = check_environment(model, entry, [crossing, unlocking])
        self.assertEqual(result["status"], "supported")
        self.assertEqual(
            [
                (w["action"], w["trajectory"], w["interval"])
                for w in result["witnesses"]
            ],
            [("cross", "hall", [0, 2]), ("unlock", "door", [0, 1])],
        )
        # Losing an intermediate readout cannot erase the physical segment. Its
        # goal correspondence remains unknown on that state.
        endpoints = {label: node for label, node in projection.items() if label != "B"}
        missing_readout = check_environment(
            replace(model, project=endpoints.__getitem__), entry, [crossing, unlocking]
        )
        self.assertEqual(
            (missing_readout["status"], missing_readout["missing_actions"]),
            ("unresolved", []),
        )
        self.assertEqual(missing_readout["witnesses"][0]["interval"], [0, 2])
        partial = check_environment(
            model,
            entry,
            [trajectory("start", ["A", "B"]), trajectory("end", ["C"]), unlocking],
        )
        self.assertEqual(
            (partial["status"], partial["missing_actions"]), ("unresolved", ["cross"])
        )
        self.assertEqual(
            check_environment(model, entry, [crossing])["missing_actions"], ["unlock"]
        )
        # A later state after all action certificates can still contradict the goal.
        disputed = Trajectory([PhysicalState("E", True)], [], "later")
        mismatch = check_environment(model, entry, [crossing, unlocking, disputed])
        self.assertEqual(mismatch["reason"], "goal_mismatch")
        self.assertEqual(mismatch["goal"]["counterexample"]["trajectory"], "later")
        self.assertEqual(
            check_environment(
                replace(model, abstract_goal=None), entry, [crossing, unlocking]
            )["reason"],
            "missing_abstract_goal",
        )

    def test_point_goal_uses_the_bound_target_even_when_the_episode_ends_short(self):
        def project(point):
            return int(point[0]) // 2

        model = ActionModel(
            0, project, GoalNodes([4]), ("right",), lambda a, src, dst: dst == src + 1
        )
        entry = PointGoalInput((0,), False, (8.5,))
        path = Trajectory([entry, PhysicalState((2,), False)], ["step"])
        self.assertEqual(check_environment(model, entry, [path])["status"], "supported")
        self.assertEqual(
            check_environment(model, entry, [])["reason"], "witness_budget"
        )

        class NearbyGoal(GoalNodes):
            def __call__(self, node):
                return any(abs(node - target) <= 1 for target in self)

        nearby = NearbyGoal([4])
        self.assertTrue(nearby(3))
        within_tolerance = replace(model, abstract_goal=nearby)
        self.assertEqual(
            check_environment(within_tolerance, entry, [path])["status"], "supported"
        )
        for goals, reason in (
            (GoalNodes([3]), "target_mismatch"),
            (GoalNodes([3, 4]), "target_mismatch"),
            (lambda _: True, "missing_search_target"),
            (None, "missing_abstract_goal"),
        ):
            result = check_environment(
                replace(model, abstract_goal=goals), entry, [path]
            )
            self.assertEqual(result["reason"], reason)
            self.assertEqual(len(result["witnesses"]), 1)

    def test_missing_declared_target_never_falls_back_to_observed_labels(self):
        domain = DiscWorld()
        state = {"robot": (0, 0), "goal": (0, 0)}
        tree = GridSearch(GridSpec(model="open"), (0, 0), (0, 0))
        rule = {"kind": "affine-grid", "origin": (0, 0), "axes": ((1, 0), (0, 1))}
        for point, reason in (
            (None, "missing_task_target"),
            ((float("nan"), 0), "missing_task_target"),
            ((1.0,), "missing_target_projection"),
        ):
            with patch.object(domain, "task_target_point", return_value=point):
                collected = EpisodeGrounding(domain)
                collected.capture_input(state)
                result = collected.check(rule, {"h": (None, tree)})["h"]
            self.assertEqual(
                (result["status"], result["reason"]), ("unresolved", reason)
            )

        # A discrete model can distinguish adjacent integer targets above float precision.
        exact = 2**53 + 1
        with patch.object(domain, "task_target_point", return_value=(np.int64(exact),)):
            collected.capture_input(state)
        self.assertEqual(collected.entry.target_point, (exact,))

    def test_missing_native_goal_never_receives_support_for_a_predicate_task(self):
        """An absent environment predicate withholds physical support."""
        domain = DiscWorld()
        domain.task_target_point = None
        state, _ = domain.reset((0, 0))
        collected = EpisodeGrounding(domain)

        def missing_goal(_state):
            raise NotImplementedError("native goal unavailable")

        domain.task_goal = missing_goal
        collected.capture_input(state)
        collected.observe(state, None)
        tree = GridSearch(GridSpec(model="open"), (0, 0), (1, 0))
        rule = {"kind": "affine-grid", "origin": (0, 0), "axes": ((1, 0), (0, 1))}
        result = collected.check(rule, {"h": (None, tree)})["h"]
        self.assertEqual(result["reason"], "missing_task_goal")
        self.assertEqual(summarized([result])["h"]["combined"], "unresolved")
