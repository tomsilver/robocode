"""Class-based policies, cached plans, and once-only counting."""

import importlib.util
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np

from robocode.planning_explanations.search.__main__ import main
from robocode.planning_explanations.search.grid_engine import (
    GridSearch,
    GridSpec,
    grid_features,
)
from robocode.planning_explanations.search.policy_discovery import (
    PolicyLimits,
    account,
    analyze_episode,
    check_partition,
    discover_policy,
    load_policy_bank,
    validate_policy,
)
from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_fixtures import (
    PLAN_ONCE,
    POLICY_FIXTURES,
)
from robocode.planning_explanations.search.policy_runner import (
    PolicyProgram,
    SearchEdit,
    apply_edit,
    local_modules,
    observe_episode,
)
from robocode.planning_explanations.search.policy_verify import (
    GridExplanation,
    GridMapping,
    abstract_edit,
    compare_run,
)

DEVELOPMENT = ((1, 0), (3, 1))
VALIDATION = ((3, 100),)
GROUND_TRUTH = (
    Path(__file__).resolve().parents[2] / "examples/planningness/ground_truth"
)

# A frontier that is only a view: rebuilt from `book` every iteration. Every
# ordinary iteration matches uniform-cost search, but a dropped entry returns.
VIEW_FRONTIER = PLAN_ONCE.replace(
    """        frontier = [(0.0, root)]
        cost, parent = {root: 0.0}, {root: None}
        while frontier:
            _, cur = heapq.heappop(frontier)
            if cur == target:
                break""",
    """        frontier = [(0.0, root)]
        cost, parent = {root: 0.0}, {root: None}
        book = {root: 0.0}
        while frontier:
            _, cur = heapq.heappop(frontier)
            del book[cur]
            if cur == target:
                break""",
).replace(
    """                    h = math.hypot(nxt[0] - target[0], nxt[1] - target[1])
                    heapq.heappush(frontier, (nc + h, nxt))""",
    """                    book[nxt] = nc
            frontier = [(p, c) for c, p in book.items()]
            heapq.heapify(frontier)""",
)


# A loop that only runs with ten or more obstacles: never seen in development.
UNSEEN_LOOP = PLAN_ONCE.replace(
    "    def get_action(self, state):\n        return self._follow(state)",
    "    def get_action(self, state):\n"
    '        if len(state["obstacles"]) >= 10:\n'
    "            k = 0\n"
    "            while k < 2:\n"
    "                k += 1\n"
    "        return self._follow(state)",
)


def run_to_end(spec: GridSpec, root, goal, free) -> tuple[GridSearch, dict]:
    """Step an abstract search to termination and compute its features."""
    engine = GridSearch(spec, root, goal, free)
    transitions = []
    while engine.phase == "ready":
        transitions.append(engine.step())
    return engine, grid_features(transitions)


def search_site(program: PolicyProgram) -> str:
    """The `while frontier:` loop; a test-only convenience, never used by discovery."""
    return next(
        s for s, info in program.sites.items() if info["source"] == "while frontier:"
    )


class GridEngineTest(unittest.TestCase):
    """The abstract family on its own, without any policy."""

    def test_stale_guard_reads_the_saved_cost_even_if_priorities_tie(self):
        """A single floating-point increment is visible in g and can vanish in g+h."""
        for field in ("g", "neg_g"):
            spec = GridSpec(
                layout="tagged",
                fields=(field,),
                priority="g+h",
                root_priority="rule",
                heuristic="euclidean",
                stale="skip_worse_cost",
            )
            engine = GridSearch(spec, (0, 0), (8, 0), lambda _: True)
            queued = math.nextafter(0.0, math.inf)
            priority = engine.rank(engine.root)
            self.assertEqual(queued + priority, priority)
            engine.frontier[0] = (
                priority,
                queued if field == "g" else -queued,
                engine.root,
            )
            self.assertEqual(engine.step().operation, "skip")
            self.assertEqual(len(engine.parents), 1)

    def test_depth_cutoff_preserves_other_branches_and_accepts_a_goal_at_the_limit(
        self,
    ):
        """Popping a boundary cell takes no expansion and does not end the search."""

        def free(cell):
            return cell[1] == 0

        for order, goal in (("lifo", (1, 0)), ("fifo", (-1, 0))):
            spec = GridSpec(selection=order, layout="states")
            engine = GridSearch(spec, (0, 0), goal, free, depth_limit=1)
            steps = [engine.step() for _ in range(3)]
            self.assertEqual(
                [s.operation for s in steps], ["expand", "depth_cutoff", "goal"]
            )
            self.assertEqual(grid_features(steps)["expansion_events"], 1)
            self.assertEqual(engine.path(), ((0, 0), goal))
            self.assertEqual(set(engine.parents), {(0, 0), (1, 0), (-1, 0)})
            zero = GridSearch(spec, (0, 0), goal, free, depth_limit=0)
            self.assertEqual(zero.step().operation, "depth_cutoff")
            self.assertEqual(zero.step().operation, "exhausted")

    def test_edited_depth_at_the_goal_is_checked_before_accepting_it(self):
        """A changed cost in either direction invalidates the queued entry."""
        spec = GridSpec(selection="lifo", stale="skip_changed_cost")
        goal = (1, 0)
        for edited in (0, 2):
            engine = GridSearch(spec, (0, 0), goal, lambda p: p == goal, depth_limit=1)
            engine.step()
            engine.costs[goal] = edited
            self.assertEqual(engine.step().operation, "skip")
            self.assertFalse(engine.reached_goal)

    def test_depth_limit_requires_unit_steps_and_a_nonnegative_integer(self):
        """A weighted distance or invalid limit cannot stand for an edge depth."""
        for spec, bound in (
            (GridSpec(selection="lifo", neighborhood=8), 3),
            (GridSpec(selection="fifo"), -1),
            (GridSpec(selection="lifo"), True),
        ):
            with self.assertRaises(ValueError):
                GridSearch(spec, (0, 0), (1, 0), lambda _: True, depth_limit=bound)

    def test_explore_everything_expands_each_reachable_cell_once(self):
        """Without a goal test, every reachable cell of a 3x3 room is expanded once."""
        engine, features = run_to_end(
            GridSpec(goal_timing="none"),
            (0, 0),
            None,
            lambda c: 0 <= c[0] <= 2 and 0 <= c[1] <= 2,
        )
        self.assertEqual(len(engine.parents), 9)
        self.assertEqual((features["N"], features["expansion_events"]), (9, 9))
        self.assertIsNone(engine.path())

    def test_stale_entries_are_reexpanded_or_skipped_by_declaration(self):
        """Lazy-deletion entries are re-expanded or skipped as declared."""
        walls = {(2, 1), (2, 2), (2, 3), (4, 3), (4, 5), (5, 3), (5, 5)}
        walls |= {(3, 3), (3, 4), (3, 5)}

        def free(c):
            return 0 <= c[0] <= 5 and 0 <= c[1] <= 5 and c not in walls

        results = {}
        for stale in ("reexpand", "skip"):
            spec = GridSpec(
                priority="g+h",
                heuristic="euclidean",
                stale=stale,
                neighborhood=8,
            )
            engine, features = run_to_end(spec, (0, 0), (5, 4), free)
            self.assertFalse(engine.reached_goal)
            results[stale] = features
        self.assertEqual(results["reexpand"]["reexpansions"], 9)
        self.assertEqual(results["skip"]["reexpansions"], 0)
        self.assertEqual(results["skip"]["N"], results["reexpand"]["N"])

    def test_declarations_reject_redundant_or_incoherent_choices(self):
        """Redundant or incoherent ingredient combinations are not in the grammar."""
        for bad in (
            {"priority": "g", "root_priority": "rule"},
            {"priority": "g+h", "heuristic": "none"},
            {"goal_timing": "none", "priority": "h", "heuristic": "euclidean"},
            {"stale": "skip", "selection": "fifo"},
            {"layout": "states", "selection": "min"},
        ):
            with self.assertRaises(ValueError):
                GridSpec(**bad)


class RunnerTest(unittest.TestCase):
    """Instrumentation of a whole class, across calls."""

    def test_runs_are_recorded_per_call_and_frames_reconstruct(self):
        """The A* run belongs to initialization; later calls only follow the plan."""
        program = PolicyProgram(PLAN_ONCE)
        trace = observe_episode(program, DiscWorld(), (1, 0))
        site = search_site(program)
        initialization = trace.calls[0]
        self.assertEqual(initialization.method, "reset")
        searches = [r for r in initialization.runs if r.site == site]
        self.assertEqual(len(searches), 1)
        self.assertEqual(searches[0].methods, ("reset", "_plan"))
        later = [r for c in trace.calls[1:] for r in c.runs if r.site == site]
        self.assertEqual(later, [])
        kinds = [kind for kind, _ in searches[0].capture.frames()]
        self.assertEqual(kinds[-1], "exit")
        self.assertEqual(kinds.count("visit"), searches[0].visits)
        _, first = next(searches[0].capture.frames())
        self.assertEqual(first["frontier"], [(0.0, first["root"])])
        self.assertIn("free", searches[0].capture.callables)

    def test_ingredients_and_models_are_checked_on_every_iteration(self):
        """The right explanation matches every iteration; near misses do not."""
        program = PolicyProgram(PLAN_ONCE)
        trace = observe_episode(program, DiscWorld(), (3, 1))
        site = search_site(program)
        run = next(r for r in trace.calls[0].runs if r.site == site)
        mapping = GridMapping(
            site, "root", "frontier", "parent", "cost", "target", "free"
        )
        right = GridSpec(priority="g+h", heuristic="euclidean")
        result, _ = compare_run(GridExplanation(right, mapping), run)
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["steps"], run.visits)
        open_grid = GridMapping(site, "root", "frontier", "parent", "cost", "target")
        for spec, chosen in (
            (GridSpec(priority="g+h", heuristic="manhattan"), mapping),
            (GridSpec(priority="g"), mapping),
            (
                GridSpec(selection="fifo", priority="g+h", heuristic="euclidean"),
                mapping,
            ),
            (GridSpec(priority="g+h", heuristic="euclidean", model="open"), open_grid),
        ):
            result, _ = compare_run(GridExplanation(spec, chosen), run)
            self.assertEqual(result["status"], "rejected", spec)


class ControlPolicyTest(unittest.TestCase):
    """Each control plants one claim; labels never reach the analyzer."""

    results: dict = {}

    @classmethod
    def setUpClass(cls):
        for name in (
            "plan_once",
            "replan_every_call",
            "unused_plan",
            "reactive",
            "reach_then_pick",
            "nested_renamed",
        ):
            program = PolicyProgram(POLICY_FIXTURES[name])
            bank = discover_policy(program, DiscWorld(), DEVELOPMENT, VALIDATION)
            cls.results[name] = (
                program,
                bank,
                validate_policy(program, DiscWorld(), bank),
            )

    def program_row(self, name: str) -> dict:
        """The single validation episode's program-level accounting."""
        return self.results[name][2]["episodes"][0]["accounting"]["program"]

    def selected(self, name: str):
        """The preselected explanation of the only search part."""
        _, bank, _ = self.results[name]
        (part,) = [p for p in bank.parts.values() if p["status"] == "search"]
        return next(e for e in part["explanations"] if e.identifier == part["selected"])

    def test_planning_at_initialization_is_counted_once(self):
        """Initialization search counts once and drives every later action."""
        row = self.program_row("plan_once")
        self.assertTrue(row["complete"])
        self.assertEqual(row["planning_events"], 1)
        self.assertGreater(row["expansion_events"], 50)
        self.assertEqual(
            row["initialization_expansion_events"], row["expansion_events"]
        )
        self.assertEqual(row["attributed_expansion_events"], row["expansion_events"])
        self.assertEqual(row["followed_plan_share"], 1.0)
        self.assertEqual(row["world_insensitive_share"], 1.0)
        spec = self.selected("plan_once").spec
        self.assertEqual(
            (spec.selection, spec.priority, spec.heuristic, spec.goal_timing),
            ("min", "g+h", "euclidean", "selection"),
        )

    def test_replanning_counts_one_search_per_call(self):
        """A planner that replans each call gets one search per call, none shared."""
        row = self.program_row("replan_every_call")
        self.assertTrue(row["complete"])
        # One search per call; a search that starts on the goal cell selects it
        # without expanding anything, so it is not a planning event.
        self.assertEqual(row["search_runs"], row["action_calls"])
        self.assertEqual(row["ran_search"], row["action_calls"])
        self.assertGreaterEqual(row["planning_events"], row["action_calls"] - 1)
        self.assertEqual(row["initialization_expansion_events"], 0)
        self.assertEqual(row["searched_share"], 1.0)
        self.assertEqual(row["followed_plan_share"], 0.0)
        self.assertGreater(
            row["expansion_events"], self.program_row("plan_once")["expansion_events"]
        )

    def test_an_unused_plan_is_verified_but_not_attributed_to_actions(self):
        """A verified, linked plan that no action follows is attributed nothing."""
        row = self.program_row("unused_plan")
        self.assertEqual(row["planning_events"], 1)
        self.assertEqual(row["followed_plan_share"], 0.0)
        self.assertEqual(row["attributed_expansion_events"], 0)
        versions = self.results["unused_plan"][2]["episodes"][0]["versions"]
        self.assertTrue(any(v["producer"] is not None for v in versions))

    def test_reactive_policy_has_no_search_parts(self):
        """A policy without search-shaped loops has no planning events."""
        _, bank, validation = self.results["reactive"]
        self.assertFalse([p for p in bank.parts.values() if p["status"] == "search"])
        self.assertEqual(self.program_row("reactive")["planning_events"], 0)
        # Only its watched obstacle for loop runs, never as a search.
        runs = validation["episodes"][0]["runs"]
        self.assertEqual({r["status"] for r in runs}, {"not_search_shaped"})

    def test_exhaustive_reachability_has_no_goal_test(self):
        """Search is recovered; a destination-keeping detour witnesses its plan."""
        spec = self.selected("reach_then_pick").spec
        self.assertEqual((spec.priority, spec.goal_timing), ("g", "none"))
        row = self.program_row("reach_then_pick")
        self.assertEqual(row["followed_plan_share"], 1.0)
        self.assertEqual(row["attributed_expansion_events"], row["expansion_events"])
        versions = self.results["reach_then_pick"][2]["episodes"][0]["versions"]
        validation = self.results["reach_then_pick"][2]
        (checked,) = validation["grounding_validation"].values()
        self.assertGreater(checked["check1_supported"], 0)
        self.assertEqual(checked["example"]["reason"], "missing_abstract_goal")
        self.assertEqual(checked["example"]["missing_actions"], [])
        probes = [p for v in versions for c in v["chains"] for p in c["probes"]]
        # Edits that lose or move the destination are out of the readout's domain.
        self.assertFalse([p for p in probes if p["status"] == "rejected"])
        self.assertTrue(
            any(
                p["edit"]["operation"] == "drop_cell" and p["status"] == "supported"
                for p in probes
            )
        )

    def test_renamed_nested_storage_gives_identical_counts(self):
        """Renamed, nested search storage changes no count."""
        mapping = self.selected("nested_renamed").mapping
        self.assertTrue(all("[" in path for path in (mapping.frontier, mapping.costs)))
        for name in ("plan_once", "nested_renamed"):
            _, bank, validation = self.results[name]
            (site,) = validation["grounding_validation"]
            rule = bank.parts[site]["grounding"]["rule"]
            self.assertEqual(rule["kind"], "affine-grid")
            np.testing.assert_allclose(
                rule["axes"], ((0.1, 0.0), (0.0, 0.1)), rtol=0, atol=1e-12
            )
        for key in ("planning_events", "expansion_events", "max_expanded_depth"):
            self.assertEqual(
                self.program_row("nested_renamed")[key],
                self.program_row("plan_once")[key],
            )

    def test_loops_without_search_shape_are_listed_not_counted(self):
        """Path-reconstruction and waypoint loops are listed, not counted."""
        _, bank, validation = self.results["plan_once"]
        statuses = sorted(p["status"] for p in bank.parts.values())
        self.assertEqual(statuses.count("not_search_shaped"), 2)
        row = self.program_row("plan_once")
        self.assertGreater(row["non_search_loop_runs"], 0)
        self.assertEqual(row["search_runs"], 1)
        self.assertTrue(validation["summary"]["complete"])

    def test_frozen_bank_round_trips_and_detects_tampering(self):
        """Replaying the frozen bank reproduces validation; edits are detected."""
        program, bank, validation = self.results["plan_once"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            bank.save(path)
            loaded = load_policy_bank(path)
            self.assertEqual(loaded.fingerprint, bank.fingerprint)
            replay = validate_policy(program, DiscWorld(), loaded)
            self.assertEqual(replay["summary"], validation["summary"])
            data = json.loads(path.read_text())
            data["validation"] = [[3, 999]]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_policy_bank(path)


class VerificationTest(unittest.TestCase):
    """Paired edits reject what ordinary agreement alone cannot."""

    def test_path_occurrences_keep_their_own_prefix_and_depth(self):
        """Two walks with the same endpoint can be edited independently."""
        root, middle, goal = (0, 0), (1, 0), (2, 0)
        grid = GridSearch(
            GridSpec(selection="lifo", layout="paths", relaxation="tree"),
            root,
            goal,
            {root, middle, goal}.__contains__,
            depth_limit=4,
        )
        while grid.phase != "done":
            grid.step()
        self.assertEqual(grid.path(), (root, middle, root, middle, goal))
        first = (root, middle, root)
        second = (root, (0, 1), root)
        live = {"agenda": [list(first), list(second)]}
        grid = GridSearch(grid.spec, root, goal, lambda _: True)
        grid.frontier = [first, second]
        edit = SearchEdit("site", 0, 0, "drop", "agenda", entry=second, heap=False)
        apply_edit(live, edit)
        abstract_edit(grid, edit)
        self.assertEqual(list(map(tuple, live["agenda"])), grid.frontier)
        self.assertEqual(grid.frontier, [first])

    def test_catalog_walks_count_expansions_and_distinct_cells(self):
        entry = GROUND_TRUTH / "bfs_no_visited.py"
        program = PolicyProgram(entry.read_text(), modules=local_modules(entry))
        bank = discover_policy(program, DiscWorld(), ((1, 0),), ((3, 100),))
        (part,) = [p for p in bank.parts.values() if p.get("selected")]
        self.assertEqual({e.spec.layout for e in part["explanations"]}, {"paths"})
        (episode,) = validate_policy(program, DiscWorld(), bank)["episodes"]
        row = episode["accounting"]["program"]
        self.assertTrue(row["complete"])
        self.assertEqual(
            (row["expansion_events"], row["N"], row["reexpansions"]), (63, 15, 48)
        )
        (run,) = [r for r in episode["runs"] if r.get("selected")]
        result = run["explanations"][run["selected"]]
        self.assertEqual(result["observed_expansion_events"], 63)

    def test_catalog_empty_routes_ground_their_moves_through_the_obstacle_test(self):
        for name, actions, counts in (
            ("bfs_no_visited", 4, (63, 66, 21)),
            ("budget_one", 8, (1, 1, 1)),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                entry = GROUND_TRUTH / f"{name}.py"
                program = PolicyProgram(entry.read_text(), modules=local_modules(entry))
                domain = DiscWorld()
                bank = discover_policy(
                    program,
                    domain,
                    (*DEVELOPMENT, (5, 2)),
                    (*VALIDATION, (15, 101), (20, 102)),
                )
                path = Path(directory) / "frozen.json"
                bank.save(path)
                loaded = load_policy_bank(path)
                (part,) = [p for p in loaded.parts.values() if p.get("selected")]
                rule = part["grounding"]["rule"]
                self.assertEqual(list(rule["model_readouts"]), ["free"])
                self.assertEqual(rule["origin"], [0.125, 0.125])
                self.assertEqual(rule["axes"], [[0.25, 0.0], [0.0, 0.25]])
                for episode, count in zip(
                    validate_policy(program, domain, loaded)["episodes"],
                    counts,
                    strict=True,
                ):
                    run = next(r for r in episode["runs"] if r.get("selected"))
                    self.assertFalse(run["reached_goal"])
                    selected = run["explanations"][part["selected"]]
                    self.assertEqual(
                        (selected["status"], selected["environment"]["status"]),
                        ("supported", "supported"),
                    )
                    self.assertEqual(len(selected["environment"]["witnesses"]), actions)
                    totals = episode["accounting"]["program"]
                    self.assertEqual(
                        (totals["expansion_events"], totals["followed_plan_share_max"]),
                        (count, 0.0),
                    )

    def test_selection_budget_is_a_frozen_input_and_honors_stale_skips(self):
        class FixedLayout(DiscWorld):
            """Vary the input budget independently of the physical map."""

            def reset(self, case):
                self.state = {
                    "robot": [0.375, 0.375],
                    "goal": [2.125, 2.125],
                    "obstacles": [[0.625, 0.375, 0.05]],
                }
                return self.copy_state(self.state), {"object_count": case[0]}

            @staticmethod
            def max_steps(case):
                return 2

        entry = GROUND_TRUTH / "dijkstra.py"
        modules = {**local_modules(entry), "dijkstra": entry.read_text()}
        source = """from dijkstra import GeneratedApproach as Planner
class GeneratedApproach(Planner):
    def reset(self, state, info):
        self.budget = info['object_count']
        super().reset(state, info)
"""
        program = PolicyProgram(source, modules=modules)
        world = FixedLayout()
        bank = discover_policy(
            program,
            world,
            ((1, 0), (2, 1)),
            ((0, 100), (1, 101), (2, 102)),
            groundings={},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            bank.save(path)
            bank = load_policy_bank(path)
        for episode in validate_policy(program, world, bank)["episodes"]:
            limit = episode["case"][0]
            row = episode["accounting"]["program"]
            self.assertTrue(row["complete"])
            self.assertEqual(row["expansion_events"], limit)
            (run,) = [r for r in episode["runs"] if r.get("selected")]
            result = run["explanations"][run["selected"]]
            self.assertEqual(
                (result["selection_budget"], result["selections"]), (limit, limit)
            )
            for probe in result["probes"]:
                self.assertTrue(probe["passed"], probe)
                op = probe["edit"]["operation"]
                edited = probe["comparison"]
                if op == "set_selection_budget":
                    self.assertEqual(edited["selection_budget"], probe["edit"]["value"])
                    self.assertEqual(
                        edited["selections"], edited["features"]["expansion_events"]
                    )
                if op == "set_queued_cost" and probe["edit"]["value"] == 2:
                    self.assertEqual(edited["selections"], 0)
            if limit == 1:
                self.assertEqual(
                    (row["stuck_searches"], row["searching_decisions"]), (1, 0)
                )
                widened = next(
                    p
                    for p in result["probes"]
                    if p["edit"]["operation"] == "set_selection_budget"
                    and p["edit"]["value"] == 2
                )
                self.assertEqual(widened["comparison"]["observed_expansion_events"], 2)

    def test_stale_pop_leaves_the_last_selection_available(self):
        root = (0, 0)
        grid = GridSearch(
            GridSpec(layout="tagged", fields=("g",), stale="skip_worse_cost"),
            root,
            (3, 0),
            lambda c: c[1] == 0 and 0 <= c[0] <= 3,
            selection_limit=1,
        )
        grid.frontier.insert(0, (-1.0, 4.0, root))
        self.assertEqual((grid.step().operation, grid.selections), ("skip", 0))
        self.assertEqual((grid.step().expanded, grid.selections), (root, 1))
        self.assertEqual(grid.step().operation, "selection_limit")
        self.assertEqual(grid.frontier_cells(), [(1, 0)])

    def test_depth_limits_are_frozen_before_validation(self):
        """A mapped limit varies by call. A fitted literal must reject a new limit."""

        class ShortWorld(DiscWorld):
            """Record the planning call even when the goal is beyond the bound."""

            @staticmethod
            def max_steps(case):
                return 2

        world = ShortWorld()
        for name, dev, held_out, expected, order in (
            ("dfs", ((2, 0), (4, 1)), ((3, 2),), "limit", "lifo"),
            ("bfs", ((2, 0), (2, 1)), ((2, 2), (3, 3)), 2, "fifo"),
        ):
            with self.subTest(policy=name):
                entry = GROUND_TRUTH / f"{name}.py"
                modules = {**local_modules(entry), name: entry.read_text()}
                # Exercise the original loops with different bounds. DFS receives
                # its bound as a helper argument. BFS reads a policy attribute.
                source = (
                    f"from {name} import GeneratedApproach as Planner\n\n"
                    "class GeneratedApproach(Planner):\n"
                    "    def reset(self, state, info):\n"
                    "        self.depth_limit = info['object_count']\n"
                    "        super().reset(state, info)\n"
                )
                program = PolicyProgram(source, modules=modules)
                bank = discover_policy(program, world, dev, held_out, groundings={})
                (site,) = [s for s, p in bank.parts.items() if p["status"] == "search"]
                part = bank.parts[site]
                self.assertEqual(
                    {e.depth_limit for e in part["explanations"]}, {expected}
                )
                self.assertEqual(
                    {e.spec.selection for e in part["explanations"]}, {order}
                )
                for episode in validate_policy(program, world, bank)["episodes"]:
                    (run,) = [r for r in episode["runs"] if r["site"] == site]
                    result = run["explanations"][part["selected"]]
                    effective = episode["case"][0]
                    if isinstance(expected, int) and effective != expected:
                        self.assertEqual(result["status"], "rejected")
                    else:
                        self.assertEqual(result["status"], "supported")
                        self.assertEqual(result["depth_limit"], effective)
                        self.assertGreater(result["depth_cutoffs"], 0)
                        self.assertEqual(
                            result["features"]["max_expanded_depth"], effective - 1
                        )

    def test_catalog_depth_first_search_witnesses_moves_and_matches_the_target(self):
        """Recover the bounded stack and count its real successor expansions."""
        entry = GROUND_TRUTH / "dfs.py"
        program = PolicyProgram(entry.read_text(), modules=local_modules(entry))
        world = DiscWorld()
        bank = discover_policy(
            program, world, (*DEVELOPMENT, (5, 2)), (*VALIDATION, (15, 101), (20, 102))
        )
        (site,) = [s for s, p in bank.parts.items() if p["status"] == "search"]
        part = bank.parts[site]
        explanation = next(
            e for e in part["explanations"] if e.identifier == part["selected"]
        )
        self.assertEqual(
            (explanation.spec.selection, explanation.depth_limit), ("lifo", "limit")
        )
        validation = validate_policy(program, world, bank)
        summary = validation["grounding_validation"][site]
        self.assertGreaterEqual(summary["check1_supported"], 1)
        self.assertGreaterEqual(summary["combined_supported"], 1)
        self.assertEqual(summary["example"]["missing_actions"], [])
        for episode, visits in zip(validation["episodes"], (44, 26, 17), strict=True):
            row = episode["accounting"]["program"]
            self.assertEqual(row["expansion_events"], visits)
            self.assertEqual(row["followed_witnessed_plan"], row["action_calls"])

    def test_catalog_iterative_deepening_grounds_every_pass_and_links_the_producer(
        self,
    ):
        """The final pass supplies the route and earlier limits use the frozen chart."""
        entry = GROUND_TRUTH / "iddfs.py"
        program = PolicyProgram(entry.read_text())
        world = DiscWorld()
        bank = discover_policy(program, world, ((1, 0),), VALIDATION)
        (site,) = [s for s, p in bank.parts.items() if p["status"] == "search"]
        part = bank.parts[site]
        self.assertEqual(program.sites[site]["function"], "depth_first")
        readout = part["grounding"]["rule"]["returned_path_readout"]
        self.assertEqual(part["readout"], readout)
        validation = validate_policy(program, world, bank)
        (episode,) = validation["episodes"]
        runs = [r for r in episode["runs"] if r["site"] == site]
        self.assertEqual(len(runs), 15)
        for run in runs:
            result = run["explanations"][part["selected"]]
            self.assertEqual(result["status"], "supported")
            env = result["environment"]
            self.assertEqual(env["status"], "supported")
            self.assertEqual(env["missing_actions"], [])
            self.assertEqual(tuple(env["goal"]["projected"]), (8, 8))
        (producer,) = [r for r in runs if r["reached_goal"]]
        (version,) = episode["versions"]
        self.assertEqual(version["links"], {readout: producer["index"]})
        (chain,) = version["chains"]
        self.assertEqual(chain["producer"], producer["index"])
        self.assertTrue(chain["probes"])
        self.assertEqual(episode["accounting"]["program"]["expansion_events"], 515)

        class OpenCorner(DiscWorld):
            """The same controller can reach this goal by either two-step route."""

            def reset(self, case):
                self.state = {
                    "robot": [0.375, 0.375],
                    "goal": [0.625, 0.625],
                    "obstacles": [],
                }
                return self.copy_state(self.state), {"object_count": 0}

        control = validate_policy(
            program, OpenCorner(), replace(bank, validation=((0, 900),))
        )
        (corner,) = control["episodes"]
        row = corner["accounting"]["program"]
        self.assertEqual(row["followed_witnessed_plan"], row["action_calls"])
        (chain,) = corner["versions"][0]["chains"]
        probe = next(p for p in chain["probes"] if p["status"] == "supported")
        witness = probe["future"][-1]
        self.assertNotEqual(witness["observed_action"], witness["ordinary_action"])
        self.assertEqual(witness["predicted_action"], witness["observed_action"])
        self.assertEqual(witness["restored_action"], witness["ordinary_action"])

    def test_catalog_discarded_bfs_witnesses_all_moves_without_plan_use(self):
        """Probe-reached cells supply the two moves missing on the cluttered layout."""
        entry = GROUND_TRUTH / "discarded_search.py"
        program = PolicyProgram(entry.read_text(), modules=local_modules(entry))
        world = DiscWorld()
        bank = discover_policy(program, world, ((1, 0),), ((20, 102),))
        (site,) = [s for s, p in bank.parts.items() if p["selected"]]
        (episode,) = validate_policy(program, world, bank)["episodes"]
        (run,) = [r for r in episode["runs"] if r["site"] == site]
        result = run["explanations"][run["selected"]]
        self.assertEqual(result["status"], "supported")
        env = result["environment"]
        self.assertEqual((env["status"], env["missing_actions"]), ("supported", []))
        moves = {w["action"]: w["trajectory"] for w in env["witnesses"]}
        self.assertEqual(set(moves), {(1, 0), (0, 1), (-1, 0), (0, -1)})
        self.assertTrue(
            all(moves[a].startswith("action probe") for a in ((1, 0), (0, 1)))
        )
        row = episode["accounting"]["program"]
        self.assertEqual(row["expansion_events"], 49)
        self.assertEqual(
            (row["followed_plan_share"], row["followed_plan_share_max"]), (0.0, 0.0)
        )

    def test_catalog_astar_verifies_expansions_and_all_eight_moves(self):
        """Exercise discovery, freezing, both checks, and an inert stale pop."""
        entry = GROUND_TRUTH / "astar.py"
        program = PolicyProgram(entry.read_text(), modules=local_modules(entry))
        world = DiscWorld()
        bank = discover_policy(
            program, world, (*DEVELOPMENT, (5, 2)), (*VALIDATION, (15, 101), (20, 102))
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frozen.json"
            bank.save(path)
            frozen = load_policy_bank(path)
        (site,) = [s for s, p in frozen.parts.items() if p["status"] == "search"]
        part = frozen.parts[site]
        (expl,) = part["explanations"]
        self.assertEqual(
            (expl.spec.priority, expl.spec.stale), ("g+h", "skip_worse_cost")
        )
        validation = validate_policy(program, world, frozen)
        for episode, visits in zip(validation["episodes"], (13, 31, 27), strict=True):
            (run,) = [r for r in episode["runs"] if r["site"] == site]
            result = run["explanations"][expl.identifier]
            self.assertEqual(
                (
                    result["observed_expansion_events"],
                    result["features"]["expansion_events"],
                ),
                (visits, visits),
            )
            self.assertTrue(
                any(
                    p["passed"] and p["edit"]["operation"] == "set_queued_cost"
                    for p in result["probes"]
                )
            )
            env = result["environment"]
            self.assertEqual(
                (env["status"], env["missing_actions"], len(env["witnesses"])),
                ("supported", [], 8),
            )
            state, _ = world.reset(episode["case"])
            goal = env["goal"]
            self.assertEqual(
                (goal["point"], goal["projected"], goal["search_goals"]),
                (tuple(state["goal"]), (8, 8), [env["abstract_goal_cell"]]),
            )
            self.assertTrue(
                any(
                    w["trajectory"].startswith("action probe") and w["controls"]
                    for w in env["witnesses"]
                )
            )
            self.assertEqual(env["attributed_policy_work"], 0)
        raw = observe_episode(program, world, (20, 102))
        (observed,) = [r for r in raw.calls[0].runs if r.site == site]
        priority_guard = replace(expl, spec=replace(expl.spec, stale="skip"))
        rejected, _ = compare_run(priority_guard, observed)
        self.assertEqual(
            (rejected["reason"], rejected["step"], rejected["observed_scan"]),
            ("expansion_mismatch", 10, False),
        )

    def test_catalog_astar_tracks_a_changed_target_and_rejects_a_fixed_search_goal(
        self,
    ):
        class MovedTarget(DiscWorld):
            def reset(self, case):
                _, info = super().reset(case)
                if case[1] == 100:
                    self.state["goal"] = [1.85, 2.13]
                return self.copy_state(self.state), info

        entry = GROUND_TRUTH / "astar.py"
        domain = MovedTarget()
        for fixed in (False, True):
            with self.subTest(fixed_search_goal=fixed):
                modules = local_modules(entry)
                if fixed:
                    modules["navigation"] = modules["navigation"].replace(
                        'cell(state["goal"])', "(8, 8)"
                    )
                program = PolicyProgram(entry.read_text(), modules=modules)
                bank = discover_policy(program, domain, DEVELOPMENT, ((0, 100),))
                result = validate_policy(program, domain, bank)
                (summary,) = result["grounding_validation"].values()
                record = summary["example"]
                self.assertTrue(result["episodes"][0]["solved"])
                self.assertEqual(summary["check1_supported"], 1)
                self.assertEqual(record["missing_actions"], [])
                self.assertEqual(record["goal"]["projected"], (7, 8))
                self.assertEqual(summary["combined_supported"], 0 if fixed else 1)
                if fixed:
                    self.assertEqual(record["reason"], "target_mismatch")
                    self.assertEqual(record["goal"]["search_goals"], [(8, 8)])
                else:
                    self.assertEqual(record["goal"]["search_goals"], [(7, 8)])

    def test_catalog_astar_passes_when_the_task_uses_its_goal_cells(self):
        class CellGoalDomain(DiscWorld):
            task_target_point = None

            @staticmethod
            def task_goal(state):
                robot, target = (
                    tuple(int(x / 0.25) for x in state[k]) for k in ("robot", "goal")
                )
                return robot == target

        entry = GROUND_TRUTH / "astar.py"
        program = PolicyProgram(entry.read_text(), modules=local_modules(entry))
        domain = CellGoalDomain()
        bank = discover_policy(program, domain, DEVELOPMENT, VALIDATION)
        (summary,) = validate_policy(program, domain, bank)[
            "grounding_validation"
        ].values()
        self.assertEqual(summary["combined_supported"], 1)
        self.assertEqual(summary["example"]["goal"]["kind"], "predicate")
        self.assertEqual(summary["example"]["missing_actions"], [])

    def test_a_rebuilt_frontier_view_fails_paired_edits(self):
        """A frontier rebuilt every iteration matches ordinarily but fails edits."""
        self.assertNotEqual(VIEW_FRONTIER, PLAN_ONCE)
        program = PolicyProgram(VIEW_FRONTIER)
        site = search_site(program)
        mapping = GridMapping(
            site, "root", "frontier", "parent", "cost", "target", "free"
        )
        explanation = GridExplanation(GridSpec(goal_timing="selection"), mapping)
        trace = observe_episode(program, DiscWorld(), (1, 0))
        run = next(r for r in trace.calls[0].runs if r.site == site)
        self.assertEqual(compare_run(explanation, run)[0]["status"], "supported")
        parts = {
            site: {
                "status": "search",
                "explanations": [explanation],
                "selected": explanation.identifier,
                "readouts": [],
            }
        }
        episode = analyze_episode(
            program, DiscWorld(), parts, (1, 0), "development", PolicyLimits()
        )
        (search,) = [r for r in episode["runs"] if r["site"] == site]
        result = search["explanations"][explanation.identifier]
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "intervention")
        self.assertEqual(result["counterexample"]["edit"]["operation"], "drop")
        self.assertIsNone(account(episode)["program"]["expansion_events"])

    def test_a_loop_unseen_in_development_is_unresolved(self):
        """A loop that first runs in validation is unresolved, not zero."""
        self.assertNotEqual(UNSEEN_LOOP, PLAN_ONCE)
        program = PolicyProgram(UNSEEN_LOOP)
        bank = discover_policy(program, DiscWorld(), ((1, 0),), ((15, 101),))
        episode = validate_policy(program, DiscWorld(), bank)["episodes"][0]
        row = episode["accounting"]["program"]
        self.assertFalse(row["complete"])
        self.assertIsNone(row["expansion_events"])
        self.assertEqual(row["explained_only_expansion_events"], 232)
        self.assertIsNone(row["stuck_searches"])
        self.assertIsNone(row["stuck_calls"])
        # The unseen loop runs in every call but does not erase plan evidence:
        # the plan stored at reset is witnessed, so every call stays credited.
        self.assertTrue(all(c["unknown_loop"] for c in episode["calls"]))
        self.assertEqual(row["followed_witnessed_plan"], row["action_calls"])
        self.assertEqual(row["unresolved_loop"], 0)

    def test_episodes_must_be_disjoint(self):
        """Validation episodes cannot reuse a development episode."""
        with self.assertRaises(ValueError):
            check_partition(((1, 0),), ((1, 0),))
        with self.assertRaises(ValueError):
            check_partition((), ((1, 0),))


class CommandLineTest(unittest.TestCase):
    """The suite writes a frozen bank before validation, and its reports."""

    def test_policy_suite_writes_reports(self):
        """The CLI freezes the bank and writes every report file."""
        with tempfile.TemporaryDirectory() as directory:
            with redirect_stdout(StringIO()):
                code = main(
                    [
                        "--suite",
                        "policy",
                        "--fixture",
                        "plan_once",
                        "--output-dir",
                        directory,
                    ]
                )
            self.assertEqual(code, 0)
            root = Path(directory) / "plan_once"
            for name in ("frozen.json", "report.json", "report.md", "report.html"):
                self.assertTrue((root / name).exists(), name)
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(summary[0]["finding"]["code"], "search_supported")
            self.assertEqual(summary[0]["mean_planning_events"], 1.0)


@unittest.skipUnless(importlib.util.find_spec("kinder"), "KinDER is not installed")
class KinderPolicyTest(unittest.TestCase):
    """The agent-written ClutteredRetrieval2D policy on one short episode pair."""

    def test_both_searches_are_recovered(self):
        """Reachability search and carry A* are both explained on real episodes."""
        # pylint: disable-next=import-outside-toplevel
        from robocode.planning_explanations.search.policy_domains import KinderDomain

        # pylint: disable-next=import-outside-toplevel
        from robocode.planning_explanations.search.policy_fixtures import (
            kinder_source,
        )

        program = PolicyProgram(kinder_source())
        domain = KinderDomain()
        self.addCleanup(domain.env.close)
        bank = discover_policy(program, domain, ((1, 0),), ((1, 100), (3, 100)))
        search = {
            program.sites[s]["function"]: p
            for s, p in bank.parts.items()
            if p["status"] == "search"
        }
        self.assertEqual(
            sorted(search),
            ["GeneratedApproach._make_carry_path", "GeneratedApproach.reset"],
        )

        def chosen(part):
            return next(
                e for e in part["explanations"] if e.identifier == part["selected"]
            )

        reach = chosen(search["GeneratedApproach.reset"]).spec
        carry = chosen(search["GeneratedApproach._make_carry_path"]).spec
        self.assertEqual((reach.priority, reach.goal_timing), ("g", "none"))
        self.assertEqual(
            (carry.priority, carry.heuristic, carry.goal_timing),
            ("g+h", "euclidean", "selection"),
        )
        # This policy enters the successor loop even for stale queue entries.
        self.assertEqual(carry.stale, "reexpand")
        development = bank.audit["development"][0]["accounting"]["program"]
        self.assertTrue(development["complete"])
        self.assertEqual(development["initialization_runs"], 1)
        self.assertGreater(
            development["followed_witnessed_plan"]
            + development["followed_unresolved_plan"],
            0,
        )
        self.assertEqual(development["followed_disproved_plan"], 0)
        sites = {
            program.sites[s]["function"]: s
            for s, p in bank.parts.items()
            if "grounding" in p
        }
        self.assertEqual(set(sites), set(search))
        site = sites["GeneratedApproach._make_carry_path"]
        init = sites["GeneratedApproach.reset"]
        rule = bank.parts[site]["grounding"]["rule"]
        self.assertEqual(rule["kind"], "affine-grid")
        np.testing.assert_allclose(rule["origin"], (0.12, 0.12), rtol=0, atol=1e-12)
        dev = bank.parts[site]["grounding"]["development"]
        self.assertEqual((dev["runs"], dev["check1_supported"]), (1, 1))
        self.assertEqual(dev["example"]["reason"], "goal_mismatch")
        self.assertEqual(dev["example"]["missing_actions"], [])
        recordings = bank.audit["development"][0]["grounding_runs"]
        initial = [r for r in recordings if r["site"] == init]
        self.assertEqual([r["call"] for r in initial], [0, 80])
        for record in initial:
            for evidence in record["evidence"].values():
                self.assertEqual(evidence["reason"], "missing_abstract_goal")
                self.assertEqual(evidence["missing_actions"], [])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            bank.save(path)
            frozen = load_policy_bank(path)
        self.assertEqual(bank.fingerprint, frozen.fingerprint)
        validation = validate_policy(program, domain, frozen)
        compared = validation["grounding_validation"][site]
        self.assertEqual((compared["runs"], compared["check1_supported"]), (1, 1))
        episodes = {tuple(e["case"]): e["runs"] for e in validation["episodes"]}
        difficult = [r for r in episodes[(3, 100)] if r["site"] == init]
        self.assertEqual(
            [r["call"] for r in difficult], [0, 97, 218, 339, 460, 581] + [702] * 5
        )
        for run in difficult:
            for result in run["explanations"].values():
                self.assertEqual(
                    result["environment"]["reason"], "missing_abstract_goal"
                )
        (run,) = (r for r in episodes[(1, 100)] if r["site"] == site)
        self.assertFalse(any(r["site"] == site for r in episodes[(3, 100)]))
        for explanation in run["explanations"].values():
            evidence = explanation["environment"]
            self.assertEqual(evidence["root"]["mapped"], evidence["root"]["expected"])
            self.assertEqual(evidence["reason"], "goal_mismatch")
            self.assertEqual(len(evidence["witnesses"]), 4)
            self.assertEqual(evidence["attributed_policy_work"], 0)


if __name__ == "__main__":
    unittest.main()
