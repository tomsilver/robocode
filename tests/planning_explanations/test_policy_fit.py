"""Ingredients proposed from development runs, then verified strictly (schema 9)."""

import heapq
import json
import math
import unittest
from dataclasses import asdict
from typing import Any

import numpy as np

from robocode.planning_explanations.search.grid_engine import GridSearch, GridSpec
from robocode.planning_explanations.search.policy_causality import (
    TAIL_AFTER,
    PlanRule,
    _path,
    bind_plan,
)
from robocode.planning_explanations.search.policy_discovery import (
    FrozenPolicyBank,
    decisions,
    discover_policy,
    validate_policy,
)
from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_fit import (
    fit_fields,
    fit_heuristics,
    fit_moves,
)
from robocode.planning_explanations.search.policy_fixtures import (
    GRID_OCTILE,
    GRID_SMOOTHED,
    PLAN_ONCE,
)
from robocode.planning_explanations.search.policy_runner import (
    RECORDER,
    PolicyProgram,
    Recorder,
    RunCapture,
    Session,
    same_snapshot,
)
from robocode.planning_explanations.search.policy_verify import (
    GridExplanation,
    GridMapping,
    _close,
    explanation_from_data,
    grid_predicate,
)

EIGHT_MOVES = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, 1.414),
    (1, -1, 1.414),
    (-1, 1, 1.414),
    (-1, -1, 1.414),
)


def octile(cell, goal, weight=1.02, ratio=0.414) -> float:
    """Astra's heuristic, written the way its source computes it."""
    ax, ay = abs(goal[0] - cell[0]), abs(goal[1] - cell[1])
    return (max(ax, ay) + ratio * min(ax, ay)) * weight


class RecorderTest(unittest.TestCase):
    """Snapshots needed by the new mappings."""

    def test_a_return_inside_a_loop_ends_its_run(self):
        """A return checkpoint closes the outer loop; nested function returns do not."""
        source = (
            "class GeneratedApproach:\n"
            "    def __init__(self, a, o, p):\n"
            "        pass\n"
            "    def find(self, n):\n"
            "        todo = [0]\n"
            "        while todo:\n"
            "            x = todo.pop()\n"
            "            helper = lambda: 1\n"
            "            def inner():\n"
            "                return 2\n"
            "            if x == n:\n"
            "                return x + helper() + inner()\n"
            "            todo.append(x + 1)\n"
        )
        program = PolicyProgram(source)
        recorder, session = Recorder(), Session()
        policy_class = program.policy_class()
        policy_class.find.__globals__[RECORDER] = recorder
        recorder.sessions.append(session)
        self.assertEqual(policy_class(None, None, None).find(2), 5)
        self.assertEqual(len(session.runs), 1)
        run = session.runs[0]
        kinds = [kind for kind, _ in run.capture.frames()]
        self.assertTrue(run.exited)
        self.assertEqual(kinds, ["visit", "visit", "visit", "return"])

    def test_boolean_grids_are_recorded_read_only(self):
        """An occupancy grid is kept once, read-only, and compared by value."""
        grid = np.zeros((3, 4), dtype=bool)
        capture = RunCapture()
        capture.record("visit", {"bad": grid})
        grid[1, 1] = True
        capture.record("visit", {"bad": grid})
        first, second = (dict(v) for _, v in capture.frames())
        self.assertFalse(first["bad"][1, 1] or first["bad"].flags.writeable)
        self.assertTrue(second["bad"][1, 1])
        self.assertTrue(same_snapshot({"bad": grid.copy()}, {"bad": grid}))
        self.assertFalse(same_snapshot({"bad": grid}, {"bad": ~grid}))


class ArrayDictionaryTest(unittest.TestCase):
    """A dictionary of paths made of numpy points (`paths[i] = route(...)`)
    cannot be encoded by its changes, since comparing two such paths compares
    arrays element by element; it is still recorded."""

    def test_a_dictionary_of_array_paths_does_not_break_recording(self):
        """Five frames, the fourth replacing one path."""
        capture = RunCapture()
        paths: dict = {}
        for i in range(3):
            paths[i] = [np.array([0.1 * i, 0.2]), np.array([0.3, 0.4 * i])]
            capture.record("visit", {"paths": paths})
        paths[0] = [np.array([9.0, 9.0]), np.array([0.3, 0.0])]
        capture.record("visit", {"paths": paths})
        capture.record("exit", {"paths": paths})
        self.assertEqual(len(list(capture.frames())), 5)


class IncrementalRecorderTest(unittest.TestCase):
    """Recording only what changed decodes to exactly the full snapshots."""

    def test_changes_decode_like_full_snapshots(self):
        """Heaps, tables, deletions, rebinding, type changes and nested lists."""
        cell = lambda i, j: (np.int64(i), np.int64(j))  # noqa: E731
        heap = [(0.0, 0.0, cell(0, 0))]
        cost, parent, nested = {cell(0, 0): 0.0}, {}, [[1]]
        incremental, reference = RunCapture(), RunCapture()
        reference.incremental = False
        for i in range(1, 30):
            if heap and i % 3:
                heapq.heappop(heap)
            c = cell(i, i % 5)
            cost[c], parent[c] = float(i), cell(i - 1, 0)
            heapq.heappush(heap, (float(i) + 0.5, float(i), c))
            if i == 10:
                del cost[cell(0, 0)]  # a removed key
            if i == 12:
                heap = list(heap)  # rebound to a new list object
            if i == 15:
                parent[cell(15, 0)] = 1  # an int ...
            if i == 16:
                parent[cell(15, 0)] = 1.0  # ... becomes an equal float
            if i == 20:
                nested[0].append(i)  # mutable items fall back to full copies
            values = {"front": heap, "cost": cost, "parent": parent, "nested": nested}
            # Both encoders see the live containers at this step.
            incremental.record("visit", values)
            reference.record("visit", values)
        for (k1, v1), (k2, v2) in zip(incremental.frames(), reference.frames()):
            self.assertEqual(k1, k2)
            self.assertTrue(same_snapshot(v1, v2))
            self.assertEqual(
                {k: type(v) for k, v in v1.items()}, {k: type(v) for k, v in v2.items()}
            )
            self.assertEqual(
                [type(v) for v in v1["parent"].values()],
                [type(v) for v in v2["parent"].values()],
            )
        self.assertEqual(incremental.length, reference.length)


class FitTest(unittest.TestCase):
    """Numbers proposed from observations; nothing here accepts an explanation."""

    def test_step_costs_snap_to_the_program_constant(self):
        """1.414 is recovered exactly from noisy cost differences."""
        steps = {
            (1, 1): [(2.0, 2.0 + 1.414), (7.414, 7.414 + 1.414)],
            (1, 0): [(0.0, 1.0)],
        }
        moves = fit_moves(steps)
        self.assertEqual(moves, EIGHT_MOVES)
        self.assertIsNone(fit_moves({(1, 0): [(0.0, 1.0), (1.0, 3.0)]}))

    def test_a_diagonal_of_root_two_is_recovered_exactly(self):
        """No decimal writes √2, and differences of float sums are off in the
        last digit; the move's own length reproduces every observation."""
        root2 = math.hypot(1, 1)
        starts = (0.0, 1.0, 2.414213562373095, 7.3, 12.65685424949238)
        steps = {(1, 1): [(a, a + root2) for a in starts], (1, 0): [(0.0, 1.0)]}
        moves = dict(((dx, dy), c) for dx, dy, c in fit_moves(steps))
        self.assertEqual(moves[(1, 1)], root2)
        self.assertEqual(moves[(-1, 1)], root2)
        self.assertEqual(moves[(1, 0)], 1.0)

    def test_priorities_that_are_plain_numbers_compare_up_to_rounding(self):
        """Frontier priorities may be numbers or tuples; rounding is not a
        mismatch, and a number never equals a tuple."""
        self.assertTrue(_close(48.17358552246078, 48.17358552246078 + 1e-12))
        self.assertFalse(_close(48.17, 50.17))
        self.assertTrue(_close((1.0, 2.0), (1.0, 2.0 + 1e-12)))
        self.assertFalse(_close(1.0, (1.0,)))

    def test_weighted_octile_heuristics_are_recovered(self):
        """Priority = g + (high + 0.414 low) * 1.02 is fitted exactly."""
        goal = (9, 4)
        entries = []
        for cell, g in (((1, 1), 1.414), ((2, 1), 2.414), ((1, 3), 3.0), ((5, 0), 6.0)):
            entries.append(((g + octile(cell, goal), g, cell), g, {"dst": goal}))
        fits = fit_heuristics(entries, "dst")
        self.assertIn(("g+h", "octile", (1.02, 0.414)), fits)
        self.assertNotIn(("g", "", ()), fits)
        self.assertEqual(fit_fields(entries), ("g",))

    def test_a_cost_ordered_heap_needs_no_heuristic(self):
        """Dijkstra priorities equal the stored costs."""
        entries = [((g, cell), g, {"dst": (5, 5)}) for cell, g in (((1, 0), 1.0),)]
        self.assertEqual(fit_heuristics(entries, "dst")[0], ("g", "", ()))
        self.assertEqual(fit_fields(entries), ())


class EngineTest(unittest.TestCase):
    """The fixed algorithm with fitted ingredients."""

    def spec(self, **changes) -> GridSpec:
        """Astra's fitted ingredients, with any changes."""
        values: dict[str, Any] = {
            "selection": "min",
            "priority": "g+h",
            "heuristic": "fitted",
            "neighborhood": 0,
            "model": "grid_blocked",
            "layout": "tagged",
            "moves": EIGHT_MOVES,
            "h_form": "octile",
            "h_coef": (1.02, 0.414),
            "corners": "no_cut",
            "root_parent": "absent",
            "fields": ("g",),
            "g_source": "entry",
            "stale": "skip",
        }
        values.update(changes)
        return GridSpec(**values)

    def test_invalid_combinations_are_refused(self):
        """Each new ingredient states what it needs."""
        for bad in (
            {"neighborhood": 8},
            {"h_form": ""},
            {"model": "open"},
            {"fields": (), "g_source": "entry"},
            {"g_source": "table"},
        ):
            with self.assertRaises(ValueError):
                self.spec(**bad)

    def test_json_round_trip_keeps_identity(self):
        """Lists from JSON become tuples again, so frozen identities survive."""
        explanation = GridExplanation(
            self.spec(),
            GridMapping("s", "src", "front", "parent", "cost", "dst", "bad"),
        )
        data = json.loads(json.dumps(asdict(explanation)))
        loaded = explanation_from_data(data)
        self.assertEqual(loaded, explanation)
        self.assertEqual(loaded.identifier, explanation.identifier)

    def test_corner_rule_grid_model_and_entry_numbers(self):
        """A blocked side cell forbids the diagonal; entries carry (f, g, cell)."""
        bad = np.zeros((5, 5), dtype=bool)
        bad[2, 1] = True
        free = grid_predicate(bad, true_means_free=False)
        engine = GridSearch(self.spec(), (1, 1), (4, 4), free)
        self.assertEqual(engine.frontier, [(0.0, 0.0, (1, 1))])
        transition = engine.step()
        self.assertNotIn((2, 2), transition.generated)
        self.assertNotIn((2, 1), transition.generated)
        self.assertIn((1, 2), transition.generated)
        self.assertNotIn((1, 1), engine.observed_parents())
        entry = next(e for e in engine.frontier if e[-1] == (0, 0))
        self.assertEqual(entry, (1.414 + octile((0, 0), (4, 4)), 1.414, (0, 0)))
        self.assertFalse(free((5, 0)))


class AstraStyleTest(unittest.TestCase):
    """The disc-world copy of Astra's A* is found, measured and validated."""

    program: PolicyProgram
    bank: FrozenPolicyBank
    validation: dict

    @classmethod
    def setUpClass(cls):
        cls.program = PolicyProgram(GRID_OCTILE)
        cls.bank = discover_policy(
            cls.program, DiscWorld(), ((1, 0), (3, 1)), ((3, 100),)
        )
        cls.validation = validate_policy(cls.program, DiscWorld(), cls.bank)

    def search(self) -> str:
        """The A* loop: the first while loop (an obstacle for loop precedes it)."""
        loops = [
            s for s in self.bank.parts if self.program.sites[s].get("loop") == "while"
        ]
        return min(loops, key=lambda s: self.program.sites[s]["line"])

    def test_ingredients_are_proposed_from_development(self):
        """Moves, weights and entry numbers come from data, not a menu."""
        (fit,) = self.bank.audit["parts"][self.search()]["fitted"]
        self.assertEqual(fit["moves"], EIGHT_MOVES)
        self.assertEqual(fit["heuristics"]["dst"], [("g+h", "octile", (1.02, 0.414))])
        self.assertEqual(fit["fields"], ("g",))

    def test_interventions_choose_where_costs_are_read(self):
        """Only explanations reading g from the heap entry survive the probes."""
        part = self.bank.parts[self.search()]
        self.assertEqual(part["status"], "search")
        specs = [e.spec for e in part["explanations"]]
        self.assertTrue(specs)
        self.assertEqual({s.g_source for s in specs}, {"entry"})
        self.assertEqual(
            {(s.stale, s.stale_margin) for s in specs}, {("skip_worse_cost", 1e-6)}
        )
        self.assertEqual(
            {(s.model, s.corners, s.root_parent) for s in specs},
            {("grid_blocked", "no_cut", "absent")},
        )

    def test_validation_is_complete(self):
        """Held-out runs are explained by the frozen explanation."""
        row = self.validation["episodes"][0]["accounting"]["program"]
        self.assertTrue(row["complete"])
        self.assertGreater(row["expansion_events"], 0)


if __name__ == "__main__":
    unittest.main()


class PartialPlanTest(unittest.TestCase):
    """A smoothed plan keeps some of the search path's cells, in order."""

    def engine(self) -> GridSearch:
        """A four-neighbour open-grid search."""
        spec = GridSpec("min", "g", "none", model="open", neighborhood=4)
        engine = GridSearch(spec, (0, 0), (3, 0))
        while engine.phase == "ready":
            engine.step()
        return engine

    def test_partial_plan_rules(self):
        """Order, a cell before the goal, and a final point inside the goal."""
        engine = self.engine()
        point = lambda c: (float(c[0]), float(c[1]))  # noqa: E731
        rule = PlanRule("path", "point", TAIL_AFTER, "some")
        path = _path(engine.parents, engine.root, (3, 0))
        corner = path[1]
        binding = bind_plan(rule, [point(corner), (3.2, 0.1)], engine, point)
        self.assertEqual((binding.endpoint, binding.cells), ((3, 0), (corner,)))
        for bad in (
            [(3.0, 0.0), (3.2, 0.1)],  # only the destination
            [point(path[2]), point(path[1]), (3.2, 0.1)],  # out of order
            [point(corner), (1.0, 0.1)],  # final point outside the goal cell
            [(9.0, 9.0), (3.2, 0.1)],  # not a tree cell
        ):
            with self.assertRaises(ValueError):
                bind_plan(rule, bad, engine, point)

    def test_smoothed_and_full_plans_are_witnessed(self):
        """Point arrays are readouts; smoothed plans get a corner-detour witness."""
        development = ((1, 0), (3, 1), (5, 2))
        for source, kept in ((GRID_OCTILE, "all"), (GRID_SMOOTHED, "some")):
            program = PolicyProgram(source)
            bank = discover_policy(program, DiscWorld(), development, ((15, 101),))
            (part,) = [p for p in bank.parts.values() if p["status"] == "search"]
            self.assertEqual(
                {(r["function"], r["kept"]) for r in part["plan_rules"]},
                {("self.points", kept)},
            )
            row = validate_policy(program, DiscWorld(), bank)["episodes"][0][
                "accounting"
            ]["program"]
            self.assertGreater(row["followed_witnessed_plan"], 0)
            self.assertEqual(row["followed_plan_share"], 1.0)


# plan_once, but the searched plan is stored in `later` and copied into a new list
# in `path` by the first action call, where no search runs. (Astra's
# `self.path = self.delivery` shares one list, so its original is followed too.)
COPIED_PLAN = PLAN_ONCE.replace(
    """    def reset(self, state, info):
        self.goal = tuple(state["goal"])
        self.path = self._plan(state["robot"], self.goal, state["obstacles"])

    def get_action(self, state):
        return self._follow(state)""",
    """    def reset(self, state, info):
        self.goal = tuple(state["goal"])
        self.later = self._plan(state["robot"], self.goal, state["obstacles"])
        self.path, self.copied = [], False

    def get_action(self, state):
        if not self.copied:
            # A new list: `later` stays as stored, only `path` is followed.
            self.path, self.copied = list(self.later), True
        return self._follow(state)""",
)


class CopiedPlanTest(unittest.TestCase):
    """A plan copied from another stored plan keeps that plan's provenance."""

    def test_a_copied_plan_shares_the_original_verdict(self):
        """Following `path` (a copy of `later`) is credited like following `later`."""
        self.assertNotEqual(COPIED_PLAN, PLAN_ONCE)
        program = PolicyProgram(COPIED_PLAN)
        bank = discover_policy(program, DiscWorld(), ((1, 0), (3, 1)), ((3, 100),))
        episode = validate_policy(program, DiscWorld(), bank)["episodes"][0]
        copies = [v for v in episode["versions"] if v["copied_from"] is not None]
        self.assertTrue(copies)
        for copy in copies:
            source = episode["versions"][copy["copied_from"]]
            self.assertEqual(source["attribute"], "later")
            self.assertEqual(copy["causal_status"], source["causal_status"])
        row = episode["accounting"]["program"]
        self.assertEqual(row["followed_unmatched_plan"], 0)
        self.assertEqual(row["followed_plan_share"], 1.0)


class DecisionMetricsTest(unittest.TestCase):
    """Searching decisions, stuck searches and per-decision search size."""

    def test_the_start_square_is_subtracted_once_per_search(self):
        """Sum runs on two grids, one with skewed axes and reversed orientation."""

        def part(axes):
            return {
                "grounding": {
                    "rule": {"kind": "affine-grid", "origin": (0, 0), "axes": axes}
                }
            }

        parts = {
            "square": part(((0.1, 0), (0, 0.1))),
            "skew": part(((0, 0.25), (0.5, 0.125))),
        }
        runs = [
            {"call": 0, "status": "supported", "features": {"N": 10}, "site": "square"},
            {"call": 2, "status": "supported", "features": {"N": 4}, "site": "square"},
            {"call": 2, "status": "supported", "features": {"N": 3}, "site": "skew"},
            {"call": 3, "status": "supported", "features": {"N": 1}},
            {"call": 4, "status": "unresolved"},
        ]
        found, stuck, stuck_calls = decisions(runs, parts)
        self.assertEqual(
            [(d["call"], d["squares"], d["searches"]) for d in found],
            [(0, 9, 1), (2, 5, 2)],
        )
        self.assertEqual((stuck, stuck_calls), (1, 1))
        self.assertAlmostEqual(found[0]["floor"], 9 * 0.01)
        self.assertAlmostEqual(found[1]["floor"], 3 * 0.01 + 2 * 0.125)
        partial, _, _ = decisions(runs, {"square": parts["square"]})
        self.assertEqual(partial[1]["squares"], 5)
        self.assertIsNone(partial[1]["floor"])

    def test_an_unknown_grid_leaves_the_floor_unknown(self):
        """A helper distance in an archived run supplies no physical scale."""
        runs = [
            {"call": 0, "status": "supported", "features": {"N": 5}, "cell_size": 1.0}
        ]
        (decision,), _, _ = decisions(runs)
        self.assertEqual(decision["squares"], 4)
        self.assertIsNone(decision["floor"])

    def test_plan_once_has_one_searching_decision(self):
        """One search at reset, then only plan following."""
        program = PolicyProgram(PLAN_ONCE)
        bank = discover_policy(program, DiscWorld(), ((1, 0),), ((3, 100),))
        result = validate_policy(program, DiscWorld(), bank)
        episode = result["episodes"][0]
        row = episode["accounting"]["program"]
        (search,) = [r for r in episode["runs"] if r["status"] == "supported"]
        calls = len(episode["calls"]) + 1
        squares = search["features"]["N"] - 1
        self.assertEqual((row["calls"], row["searching_decisions"]), (calls, 1))
        self.assertAlmostEqual(row["planning_rate"], 1 / calls)
        self.assertEqual(row["squares_per_decision"]["median"], squares)
        # This policy uses a 0.1 m by 0.1 m grid.
        self.assertAlmostEqual(row["floor_per_decision"]["mean"], squares * 0.01)
        self.assertAlmostEqual(row["prev_planning_score"], squares / calls)
        self.assertAlmostEqual(
            result["summary"]["mean"]["prev_planning_score"], squares / calls
        )
        self.assertEqual(result["summary"]["pooled"]["searching_decisions"], 1)
