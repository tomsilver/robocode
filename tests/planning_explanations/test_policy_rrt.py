"""Sampling-tree searches (RRT, RRT-Connect): small examples of what is explained.

The suite includes:
- hand-made runs of a few loop passes with round numbers, checked by the replay
  engine directly (one tree and two trees, plus runs that break the rules);
- three tiny disc-world policies analyzed end to end: an RRT planned once, an
  RRT-Connect planned once, and a tree that grows from a random node instead of
  the nearest one (a sampling planner outside the family: unknown, never zero);
- physical action witnesses and paired task executions in DiscWorld, a four-axis
  test world, and KinDER Motion2D.
"""

import importlib.util
import math
import random
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import numpy as np
import yaml

from robocode.planning_explanations.search.policy_discovery import (
    discover_policy,
    load_policy_bank,
    validate_policy,
)
from robocode.planning_explanations.search.policy_domains import DiscWorld, KinderDomain
from robocode.planning_explanations.search.policy_fixtures import (
    RRT_CONNECT,
    RRT_ONCE,
    RRT_POLICY_BASE,
)
from robocode.planning_explanations.search.policy_grounding import (
    Trajectory,
    check_environment,
)
from robocode.planning_explanations.search.policy_grounding_adapters import (
    AffineGrid,
    EpisodeGrounding,
)
from robocode.planning_explanations.search.policy_rrt import (
    RrtExplanation,
    RrtMapping,
    RrtReplay,
    RrtSpec,
    _weight,
    compare_rrt,
    fewest_read,
    fit_rrt,
    mostly_read,
    rrt_bindings,
    rrt_proposals,
)
from robocode.planning_explanations.search.policy_rrt_grounding import (
    ConfigurationChart,
    ConnectBinding,
    RrtOutput,
    RrtTrial,
    find_proposal,
    rrt_model,
    witness_waypoints,
)
from robocode.planning_explanations.search.policy_rrt_plans import (
    TREE_READOUT,
    on_tree_path,
)
from robocode.planning_explanations.search.policy_runner import (
    PolicyProgram,
    RunCapture,
    RunRecord,
    SearchEdit,
    Session,
    apply_edit,
    run_episode,
)
from robocode.planning_explanations.search.policy_task_execution import paired_rollout
from robocode.planning_explanations.search.selectors import path_steps


def run_of(*frames, end="exit") -> RunRecord:
    """A run whose loop checkpoints hold the given locals; the last one ends it."""
    run = RunRecord("site", 0, ("reset",), RunCapture())
    for index, values in enumerate(frames):
        run.capture.record(end if index == len(frames) - 1 else "visit", values)
    run.exited = True
    return run


# One tree, steps of at most 1.0 (length), the target in `q`.
ONE_TREE = RrtExplanation(
    RrtSpec(1, "first", (1.0, 1.0), (), "round", (1.0, 1.0)),
    RrtMapping("site", ("nodes",), ("parent",), "q"),
)
# Two trees that swap roles every pass; the connect phase also steps 1.0.
TWO_TREES = RrtExplanation(
    RrtSpec(2, "alternate", (1.0, 1.0), (), "round", (1.0, 1.0)),
    RrtMapping("site", ("a", "b"), ("pa", "pb"), "q"),
)


def one_tree_run(second_parent=1, second_node=(1.0, 1.0)) -> RunRecord:
    """Start at (0, 0). Pass 1 aims at (3, 0): node (1, 0). Pass 2 aims at (1, 2):
    the nearest node is (1, 0), so node (1, 1) hangs off it. Pass 3 aims at
    (-3, 0) and is blocked: nothing is added. Then the loop ends."""
    start = {"nodes": [(0.0, 0.0)], "parent": [-1]}
    first = {"nodes": [(0.0, 0.0), (1.0, 0.0)], "parent": [-1, 0], "q": (3.0, 0.0)}
    second = {
        "nodes": [(0.0, 0.0), (1.0, 0.0), second_node],
        "parent": [-1, 0, second_parent],
        "q": (1.0, 2.0),
    }
    blocked = {**second, "q": (-3.0, 0.0)}
    return run_of(start, first, second, blocked, blocked)


def two_tree_run(extra_pass=False) -> RunRecord:
    """Trees at (0, 0) and (3, 0). Pass 1 aims at (-2, 0): the first tree adds
    (-1, 0); the second tree then steps toward it, (2, 0), (1, 0), (0, 0), and
    reaches (-1, 0). The trees met, so the search returns."""
    start = {"a": [(0.0, 0.0)], "pa": [-1], "b": [(3.0, 0.0)], "pb": [-1]}
    met = {
        "a": [(0.0, 0.0), (-1.0, 0.0)],
        "pa": [-1, 0],
        "b": [(3.0, 0.0), (2.0, 0.0), (1.0, 0.0), (0.0, 0.0), (-1.0, 0.0)],
        "pb": [-1, 0, 1, 2, 3],
        "q": (-2.0, 0.0),
    }
    frames = [start, met, met] if extra_pass else [start, met]
    return run_of(*frames, end="exit" if extra_pass else "return")


class HandMadeRunsTest(unittest.TestCase):
    """The replay engine on runs small enough to check by hand."""

    def test_one_tree_is_explained_node_by_node(self):
        """Two nodes added, one blocked pass, depth 2, both targets out of reach."""
        result, engine = compare_rrt(ONE_TREE, one_tree_run())
        self.assertEqual(result["status"], "supported", result)
        features = result["features"]
        self.assertEqual(features["M"], 2)
        self.assertEqual(features["samples"], 3)
        self.assertEqual(features["max_expanded_depth"], 2)
        self.assertEqual(features["truncated_steps"], 2)
        self.assertEqual(features["unit"], "node")
        self.assertIsNotNone(engine)

    def test_a_node_hung_off_the_wrong_parent_is_rejected(self):
        """(1, 1) attached to the start, which is not the node nearest (1, 2)."""
        result, _ = compare_rrt(ONE_TREE, one_tree_run(second_parent=0))
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "node_mismatch")

    def test_a_step_longer_than_the_limit_is_rejected(self):
        """(1, 2) is two units from (1, 0); the limit is one."""
        result, _ = compare_rrt(ONE_TREE, one_tree_run(second_node=(1.0, 2.0)))
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "node_mismatch")

    def test_a_box_step_limit_is_a_different_explanation(self):
        """Aiming at (3, 3) from (0, 0): a box limit of 1 per axis lands on (1, 1),
        a length limit of 1 on (0.707, 0.707). The run lands on (1, 1)."""
        box = RrtExplanation(
            RrtSpec(1, "first", (1.0, 1.0), (), "max", (1.0, 1.0)),
            ONE_TREE.mapping,
        )
        start = {"nodes": [(0.0, 0.0)], "parent": [-1]}
        diagonal = {
            "nodes": [(0.0, 0.0), (1.0, 1.0)],
            "parent": [-1, 0],
            "q": (3.0, 3.0),
        }
        run = run_of(start, diagonal, diagonal)
        self.assertEqual(compare_rrt(box, run)[0]["status"], "supported")
        self.assertEqual(compare_rrt(ONE_TREE, run)[0]["status"], "rejected")

    def test_two_trees_meet_and_the_search_ends(self):
        """One node in the first tree, four connect steps in the second."""
        result, _ = compare_rrt(TWO_TREES, two_tree_run())
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual(result["features"]["M"], 5)
        self.assertEqual(result["features"]["connect_nodes"], 4)
        self.assertTrue(result["reached_goal"])

    def test_running_on_after_the_trees_met_is_rejected(self):
        """The explanation says the search ends when the trees meet."""
        result, _ = compare_rrt(TWO_TREES, two_tree_run(extra_pass=True))
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "ran_past_meeting")

    def test_a_blocked_step_may_keep_its_free_part(self):
        """Pass 2 stops at (1, 0.5), halfway to (1, 1): a collision cut it. Only
        an explanation that keeps the free part of blocked steps allows it, and
        only on the straight way; the cut step does not test the step limit."""
        partial = RrtExplanation(replace(ONE_TREE.spec, partial=True), ONE_TREE.mapping)
        run = one_tree_run(second_node=(1.0, 0.5))
        self.assertEqual(compare_rrt(ONE_TREE, run)[0]["reason"], "node_mismatch")
        result, _ = compare_rrt(partial, run)
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual(result["features"]["shortened_steps"], 1)
        self.assertEqual(result["features"]["truncated_steps"], 1)
        off_the_way = one_tree_run(second_node=(1.2, 0.5))
        self.assertEqual(
            compare_rrt(partial, off_the_way)[0]["reason"], "node_mismatch"
        )

    def test_an_explanation_reading_more_steps_than_it_tests_is_refused(self):
        """Cut steps are read from the run and can hide a step limit fitted too
        large, so whole steps at the limit must be at least as many."""
        partial = RrtExplanation(replace(ONE_TREE.spec, partial=True), ONE_TREE.mapping)
        even = [{"features": {"truncated_steps": 2, "shortened_steps": 2}}]
        more = [{"features": {"truncated_steps": 1, "shortened_steps": 2}}]
        self.assertFalse(mostly_read(partial, even))
        self.assertTrue(mostly_read(partial, more))
        self.assertFalse(mostly_read(ONE_TREE, more))

    def test_a_tree_grown_before_the_loop_is_read_not_predicted(self):
        """The tree holds (0, 0) and (1, 0) when the loop starts; the loop adds
        (1, 1) toward (1, 2). Only that node is the search's."""
        start = {"nodes": [(0.0, 0.0), (1.0, 0.0)], "parent": [-1, 0]}
        grown = {
            "nodes": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)],
            "parent": [-1, 0, 1],
            "q": (1.0, 2.0),
        }
        run = run_of(start, grown, grown)
        result, engine = compare_rrt(ONE_TREE, run)
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual(result["features"]["M"], 1)
        self.assertEqual(result["features"]["max_expanded_depth"], 2)
        assert engine is not None
        self.assertEqual(engine.initial, [2])
        self.assertEqual(
            {role["trees"] for role in rrt_bindings([run])},
            {(("nodes", "parent", ""),)},
        )
        # Parent links that point forward are no tree.
        forward = run_of({**start, "parent": [1, -1]}, grown, grown)
        result, _ = compare_rrt(ONE_TREE, forward)
        self.assertEqual(result["reason"], "configuration_mismatch")


# ------------------------------------------- trees kept in numpy arrays ---

CAP = 80  # rows: more than 64 numbers in both arrays, so recorded as arrays


def table(*points) -> tuple[np.ndarray, np.ndarray]:
    """A preallocated tree: `CAP` rows of zeros with `points` on top, and
    parents of -1 (each frame gets fresh arrays, as a real run's would differ)."""
    nodes, parents = np.zeros((CAP, 2)), np.full(CAP, -1)
    nodes[: len(points)] = points
    return nodes, parents


def array_tree_run() -> RunRecord:
    """`one_tree_run` again, stored the numpy way: a table of `CAP` rows, a
    parent array and a counter `n` of the rows in use."""
    frames = []
    for points, links, q in (
        ([(0, 0)], [], None),
        ([(0, 0), (1, 0)], [0], (3.0, 0.0)),
        ([(0, 0), (1, 0), (1, 1)], [0, 1], (1.0, 2.0)),
        ([(0, 0), (1, 0), (1, 1)], [0, 1], (-3.0, 0.0)),
        ([(0, 0), (1, 0), (1, 1)], [0, 1], (-3.0, 0.0)),
    ):
        nodes, parents = table(*points)
        parents[1 : len(points)] = links
        frame = {"nodes": nodes, "parent": parents, "n": len(points)}
        frames.append(frame if q is None else {**frame, "q": q})
    return run_of(*frames)


def swapping_run() -> RunRecord:
    """Two trees in arrays whose variables swap after every pass, as in
    `a, b = b, a`. Tree A starts at (0, 0), tree B at (3, 0). Pass 1 (A in `a`):
    target (0, 5), A adds (0, 1), B's connect step is blocked. Swap. Pass 2 (B in
    `a`): target (3, -5), B adds (3, -1), A's connect step is blocked. Swap."""
    tree_a, tree_b = table((0, 0)), table((3, 0))
    grown_a, grown_b = table((0, 0), (0, 1)), table((3, 0), (3, -1))
    grown_a[1][1] = grown_b[1][1] = 0
    start = {"a": tree_a[0], "pa": tree_a[1], "na": 1}
    start.update({"b": tree_b[0], "pb": tree_b[1], "nb": 1})
    first = {"a": tree_b[0], "pa": tree_b[1], "na": 1, "q": (0.0, 5.0)}
    first.update({"b": grown_a[0], "pb": grown_a[1], "nb": 2})
    second = {"a": grown_a[0], "pa": grown_a[1], "na": 2, "q": (3.0, -5.0)}
    second.update({"b": grown_b[0], "pb": grown_b[1], "nb": 2})
    return run_of(start, first, second, second)


ARRAY_TREES = RrtExplanation(
    RrtSpec(2, "alternate", (1.0, 1.0), (), "round", (1.0, 1.0)),
    RrtMapping("site", ("a", "b"), ("pa", "pb"), "q", ("na", "nb")),
)


class ArrayTreesTest(unittest.TestCase):
    """Trees kept in preallocated numpy arrays with a counter of rows in use."""

    def test_arrays_are_recorded_but_kept_out_of_ordinary_frames(self):
        """Only the changed entries are stored; other readers never see them."""
        run = array_tree_run()
        plain = [dict(values) for _, values in run.capture.frames()]
        self.assertTrue(all("nodes" not in values for values in plain))
        last = None
        for _, values in run.capture.frames(arrays=True):
            last = values
        assert last is not None
        self.assertEqual(last["nodes"][:3].tolist(), [[0, 0], [1, 0], [1, 1]])
        self.assertEqual(last["parent"][:3].tolist(), [-1, 0, 1])

    def test_an_array_tree_is_explained_like_a_list_tree(self):
        """The same two nodes, the same blocked pass, read through the counter."""
        explanation = RrtExplanation(
            ONE_TREE.spec, RrtMapping("site", ("nodes",), ("parent",), "q", ("n",))
        )
        result, _ = compare_rrt(explanation, array_tree_run())
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual(result["features"]["M"], 2)
        self.assertEqual(result["features"]["truncated_steps"], 2)

    def test_the_counter_and_paths_are_found_from_shapes(self):
        """Binding finds the table, the parents and the counter, nothing else."""
        roles = rrt_bindings([array_tree_run()])
        self.assertEqual(
            {(role["trees"], role["target"]) for role in roles},
            {((("nodes", "parent", "n"),), "q")},
        )

    def test_trees_are_followed_when_their_variables_swap(self):
        """`a` holds a different tree after every pass; each tree is followed
        by its contents, so both passes are checked against the right tree."""
        result, _ = compare_rrt(ARRAY_TREES, swapping_run())
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual(result["features"]["M"], 2)
        self.assertEqual(result["features"]["truncated_steps"], 2)


def grown_run(spec: RrtSpec, start: tuple, draw, passes: int = 200) -> RunRecord:
    """An RRT grown by the engine itself under `spec`, from `start` toward the
    targets `draw(rng)` gives. Nothing is ever blocked."""
    rng = random.Random(1)
    nodes: list[tuple] = [tuple(start)]
    parent = [-1]
    engine = RrtReplay(spec, [nodes])
    run = RunRecord("site", 0, ("reset",), RunCapture())
    run.capture.record("visit", {"nodes": list(nodes), "parent": list(parent)})
    q = start
    for _ in range(passes):
        q = draw(rng)
        index, new, _ = engine.extend(0, np.array(q))
        engine.add(0, new, index)
        nodes.append(tuple(float(v) for v in new))
        parent.append(index)
        run.capture.record(
            "visit", {"nodes": list(nodes), "parent": list(parent), "q": q}
        )
    run.capture.record("exit", {"nodes": list(nodes), "parent": list(parent), "q": q})
    run.exited = True
    return run


def pose_run(passes: int = 200) -> tuple[RunRecord, RrtSpec]:
    """An RRT over (x, y, angle) poses with Astra seed 42's numbers: angle
    differences wrapped and weighted 0.25², a box step of 0.12 m and 0.45 rad,
    new angles wrapped back."""
    spec = RrtSpec(
        1, "first", (1.0, 1.0, 0.0625), (2,), "max", (0.12, 0.12, 0.45), True
    )

    def draw(rng):
        return (
            rng.uniform(0, 2.5),
            rng.uniform(0, 2.5),
            rng.uniform(-math.pi, math.pi),
        )

    return grown_run(spec, (1.0, 1.0, 0.0), draw, passes), spec


def supported(role: dict, run: RunRecord) -> list[RrtExplanation]:
    """The proposals for `role` that explain `run`, as discovery keeps them
    (fewest step lengths read from the run)."""
    found = []
    for explanation in rrt_proposals("site", [role], [run]):
        result = compare_rrt(explanation, run)[0]
        if result["status"] == "supported":
            found.append((explanation, [result]))
    return fewest_read(found)


# A tree kept inside a helper object, and a target the pass overwrites: the
# sampled target is shifted in place, used, then replaced by the new node.
HIDDEN = """
import numpy as np


class Tree:
    def __init__(self, root):
        self.q = np.zeros((100, 3))
        self.q[0] = root
        self.n = 1
        self.parent = [-1]

    def add(self, point, parent):
        self.q[self.n] = point
        self.parent.append(parent)
        self.n += 1


class GeneratedApproach:
    def __init__(self, action_space, observation_space, primitives):
        self.rng = np.random.default_rng(0)
        self.plan = np.zeros((80, 3))

    def reset(self, state, info):
        trees = [Tree((0.0, 0.0, 0.0))]
        for _ in range(3):
            target = self.rng.uniform(0, 1, size=3)
            target[0] += 1.0
            trees[0].add(target * 0.5, 0)
            target = trees[0].q[trees[0].n - 1].copy()

    def get_action(self, state):
        return (0.0, 0.0)
"""


def hidden_run() -> RunRecord:
    """The one run of HIDDEN's loop."""
    program = PolicyProgram(HIDDEN)
    session = Session()
    program.recorder.sessions.append(session)
    program.policy_class(True)(None, None, None).reset(None, None)
    program.recorder.sessions.pop()
    assert len(session.runs) == 1
    return session.runs[0]


class HiddenTreesTest(unittest.TestCase):
    """What snapshots miss, recorded for the RRT reader only."""

    def test_a_helper_objects_tree_is_recorded_by_path(self):
        """`trees[0].q` (a table), `.n` (a counter) and `.parent` (a list of
        indices, as an array); the policy's own attributes stay unrecorded."""
        frames = [dict(v) for _, v in hidden_run().capture.frames(arrays=True)]
        last = frames[-1]
        self.assertEqual(last["trees[0].n"], 4)
        self.assertEqual(last["trees[0].parent"].tolist(), [-1, 0, 0, 0])
        self.assertEqual(last["trees[0].q"].shape, (100, 3))
        self.assertTrue(all("self.plan" not in f for f in frames))

    def test_a_target_overwritten_in_the_pass_is_kept(self):
        """`target` is set twice per pass: `target@0` is the sampled target as it
        stood when replaced (shifted in place), `target@1` the new node."""
        frames = [dict(v) for _, v in hidden_run().capture.frames(arrays=True)]
        second = frames[1]
        sampled, node = np.array(second["target@0"]), np.array(second["target@1"])
        self.assertGreater(sampled[0], 1.0)  # the in-place shift is included
        self.assertTrue(np.allclose(node, sampled * 0.5))
        self.assertTrue(np.allclose(second["trees[0].q"][1], node))

    def test_ordinary_frames_are_unchanged(self):
        """Every other reader sees no object paths and no pass values."""
        for _, values in hidden_run().capture.frames():
            self.assertFalse([k for k in values if "." in k or "@" in k])

    def test_a_moved_node_moves_in_every_copy_of_the_tree(self):
        """A tree kept as a list and mirrored in a numpy table (the one the
        nearest-node search reads) is one tree: both copies move; the other
        tree, which shares no rows with it, does not."""
        trees = [
            [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
            [np.array([5.0, 5.0, 0.0])],
        ]
        mirror = [np.zeros((10, 3)), np.zeros((10, 3))]
        mirror[0][:2] = trees[0]
        mirror[1][:1] = trees[1]
        values = {"trees": trees, "arrays": mirror}
        edit = SearchEdit(
            "site", 0, 1, "move_node", "trees[0]", entry=(1.0, 0.5, 0.0), cell=(1,)
        )
        apply_edit(values, edit)
        self.assertEqual(tuple(trees[0][1]), (1.0, 0.5, 0.0))
        self.assertEqual(tuple(mirror[0][1]), (1.0, 0.5, 0.0))
        self.assertEqual(tuple(mirror[1][1]), (0.0, 0.0, 0.0))

    def test_paths_enter_attributes(self):
        """Node paths may step through attributes, never private ones."""
        self.assertEqual(
            path_steps("trees[0].q"), ("trees", (("item", 0), ("attr", "q")))
        )
        for bad in ("trees[i].q", "x.__dict__", "f(x)"):
            with self.assertRaises(ValueError):
                path_steps(bad)

    def test_a_grouped_step_limit_is_a_different_explanation(self):
        """Aiming at (3, 4, 0.1) from the origin: x and y share one length of 1,
        the angle has its own limit of 1. The grouped limit lands on (0.6, 0.8,
        0.02); a box limit of 1 lands on (0.75, 1, 0.025), and a plain length
        of 1 just short of the grouped point."""
        grouped = RrtExplanation(
            RrtSpec(
                1,
                "first",
                (1.0, 1.0, 1.0),
                (),
                "groups",
                (1.0, 1.0, 1.0),
                groups=((0, 1), (2,)),
            ),
            ONE_TREE.mapping,
        )
        start = {"nodes": [(0.0, 0.0, 0.0)], "parent": [-1]}
        step = {
            "nodes": [(0.0, 0.0, 0.0), (0.6, 0.8, 0.02)],
            "parent": [-1, 0],
            "q": (3.0, 4.0, 0.1),
        }
        run = run_of(start, step, step)
        self.assertEqual(compare_rrt(grouped, run)[0]["status"], "supported")
        for norm in ("max", "round"):
            other = RrtExplanation(
                replace(grouped.spec, norm=norm, groups=()), ONE_TREE.mapping
            )
            self.assertEqual(compare_rrt(other, run)[0]["reason"], "node_mismatch")


class TreePlansTest(unittest.TestCase):
    """Reading a stored plan out of the trees, and moving a node."""

    def test_a_plan_is_read_out_of_the_path_through_both_trees(self):
        """`two_tree_run`'s path: (0, 0), (-1, 0) | (-1, 0), (0, 0), (1, 0),
        (2, 0), (3, 0). A smoothed plan keeps some of it, in order, to the end."""
        _, engine = compare_rrt(TWO_TREES, two_tree_run())
        self.assertIsNotNone(
            on_tree_path(((-1.0, 0.0), (2.0, 0.0), (3.0, 0.0)), engine)
        )
        # Read either way round: the plan may start at the other tree's root.
        self.assertIsNotNone(
            on_tree_path(((1.0, 0.0), (-1.0, 0.0), (0.0, 0.0)), engine)
        )
        # Only the goal: no node the search added, so no route.
        self.assertIsNone(on_tree_path(((3.0, 0.0),), engine))
        # Out of order, or stopping short of the end.
        self.assertIsNone(on_tree_path(((2.0, 0.0), (-1.0, 0.0), (3.0, 0.0)), engine))
        self.assertIsNone(on_tree_path(((-1.0, 0.0), (2.0, 0.0)), engine))

    def moved_run(self, follows: bool) -> RunRecord:
        """`one_tree_run` with (1, 0) moved to (1, 0.5) right after it was added.
        Pass 2 aims at (1, 2): the nearest node is now (1, 0.5), so the next
        node is (1, 1.5); a policy that ignored the move would add (1, 1)."""
        run = RunRecord("site", 0, ("reset",), RunCapture())
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        run.capture.record("visit", {"nodes": [nodes[0]], "parent": [-1]})
        run.capture.record(
            "visit", {"nodes": list(nodes), "parent": [-1, 0], "q": (3.0, 0.0)}
        )
        moved = [(0.0, 0.0), (1.0, 0.5)]
        run.capture.record(
            "edited", {"nodes": list(moved), "parent": [-1, 0], "q": (3.0, 0.0)}
        )
        grown = moved + [(1.0, 1.5) if follows else (1.0, 1.0)]
        second = {"nodes": grown, "parent": [-1, 0, 1], "q": (1.0, 2.0)}
        run.capture.record("visit", second)
        run.capture.record("exit", second)
        run.exited = True
        return run

    def test_a_moved_node_is_followed_by_the_engine(self):
        """Every later step is predicted from the moved node."""
        edit = SearchEdit(
            "site", 0, 1, "move_node", "nodes", entry=(1.0, 0.5), cell=(1,)
        )
        result, _ = compare_rrt(ONE_TREE, self.moved_run(True), edit)
        self.assertEqual(result["status"], "supported", result)
        result, _ = compare_rrt(ONE_TREE, self.moved_run(False), edit)
        self.assertEqual(result["reason"], "node_mismatch")


class FittingTest(unittest.TestCase):
    """Ingredients are fitted from development runs, then checked like any claim."""

    def test_pose_ingredients_are_recovered(self):
        """Box limits, angle wrapping and the angle weight come back from the run."""
        run, truth = pose_run()
        (role,) = [r for r in rrt_bindings([run]) if r["target"] == "q"]
        fits = {fit["wrap"]: fit for fit in fit_rrt(role, [run])}
        fit = fits[(2,)]
        self.assertEqual(fit["caps"]["max"], truth.caps)
        low, high = fit["weight_ranges"][-1]
        self.assertLessEqual(low, 0.0625)
        self.assertGreaterEqual(high, 0.0625)
        explanations = supported(role, run)
        self.assertTrue(explanations)
        self.assertTrue(
            all(e.spec.wrap == (2,) and e.spec.norm == "max" for e in explanations)
        )

    def test_four_numbers_with_a_weighted_round_step_are_recovered(self):
        """(x, y, angle, arm), as several ClutteredStorage2D policies plan: the
        angle and arm differences scaled by 0.35 and 0.7, in the nearest-node
        choice and in one step length of 0.2. Nothing says which number is the
        angle: x also spans more than half a turn, but wrapping it would leave
        steps not heading for their targets."""
        radii = (0.2, 0.2, 0.2 / 0.35, 0.2 / 0.7)
        weights = (1.0, 1.0, 0.35**2, 0.7**2)
        spec = RrtSpec(1, "first", weights, (2,), "round", radii, True)

        def draw(rng):
            return (
                rng.uniform(0.2, 4.8),
                rng.uniform(0.2, 2.4),
                rng.uniform(-math.pi, math.pi),
                rng.uniform(0.2, 0.8),
            )

        run = grown_run(spec, (2.5, 1.2, 0.0, 0.5), draw, 300)
        (role,) = [r for r in rrt_bindings([run]) if r["target"] == "q"]
        fits = fit_rrt(role, [run])
        self.assertEqual({fit["wrap"] for fit in fits}, {(2,)})
        fit = fits[0]
        # The step limit comes back as written: one length and two scales.
        self.assertTrue(np.allclose(fit["caps"]["round"], radii, rtol=1e-12))
        for (low, high), weight in zip(fit["weight_ranges"], weights[1:]):
            self.assertLessEqual(low, weight + 1e-9)
            self.assertGreaterEqual(high, weight - 1e-9)
        explanations = supported(role, run)
        self.assertTrue(explanations)
        self.assertTrue(all(e.spec.norm == "round" for e in explanations))

    def test_ten_joints_need_no_layout(self):
        """A PR2-like planner: base x, y and yaw plus seven arm joints, an
        unweighted nearest-node choice and a box step of 0.19 in every joint."""
        spec = RrtSpec(1, "first", (1.0,) * 10, (), "max", (0.19,) * 10)

        def draw(rng):
            return tuple(rng.uniform(-1.5, 1.5) for _ in range(10))

        run = grown_run(spec, (0.0,) * 10, draw, 150)
        (role,) = [r for r in rrt_bindings([run]) if r["target"] == "q"]
        fits = fit_rrt(role, [run])
        self.assertEqual(len(fits), 1)
        fit = fits[0]
        self.assertEqual(fit["weights"], spec.weights)
        self.assertEqual(fit["caps"]["max"], spec.caps)
        self.assertTrue(
            any(e.spec == spec for e in supported(role, run)), supported(role, run)
        )

    def test_a_grouped_step_limit_is_recovered(self):
        """Astra seed 24's limit, `max(hypot(dx, dy) / 0.2, |dθ| / 0.6)`, and its
        nearest weights (1, 1, 0.04), grown by the engine: the grouping, the
        limits and the angle come back from the run."""
        spec = RrtSpec(
            1,
            "first",
            (1.0, 1.0, 0.04),
            (2,),
            "groups",
            (0.2, 0.2, 0.6),
            True,
            groups=((0, 1), (2,)),
        )

        def draw(rng):
            return (
                rng.uniform(0, 2.5),
                rng.uniform(0, 2.5),
                rng.uniform(-math.pi, math.pi),
            )

        run = grown_run(spec, (1.0, 1.0, 0.0), draw, 300)
        (role,) = [r for r in rrt_bindings([run]) if r["target"] == "q"]
        limits = {
            (norm, groups, caps)
            for fit in fit_rrt(role, [run])
            for norm, groups, caps, _ in fit["limits"]
        }
        self.assertIn(("groups", ((0, 1), (2,)), (0.2, 0.2, 0.6)), limits)
        self.assertTrue(any(e.spec == spec for e in supported(role, run)))

    def test_an_angle_weight_written_as_a_factor_is_found(self):
        """Seed 42 scales the angle difference by 0.25 before squaring. Its
        development interval also holds 0.06, but 0.25² is as short to write."""
        self.assertEqual(_weight(0.0597, 0.0714), 0.0625)
        # Here the weight itself is the shorter number (0.1, against 0.31²).
        self.assertEqual(_weight(0.095, 0.105), 0.1)


# --------------------------------------------------- disc-world policies ---

# RRT-Connect again, kept in preallocated numpy arrays with counters of rows in
# use, and the tree variables swapped after every pass (`a, b = b, a`).
ARRAY_CONNECT = (
    RRT_POLICY_BASE.replace("import random\n", "import random\n\nimport numpy as np\n")
    + """
    def _connect(self, start, goal, obstacles):
        cap = 2000
        a, b = np.zeros((cap, 2)), np.zeros((cap, 2))
        pa, pb = np.full(cap, -1), np.full(cap, -1)
        a[0], b[0] = start, goal
        na, nb, swapped = 1, 1, False
        for turn in range(2000):
            q = (self.rng.uniform(0, 2.5), self.rng.uniform(0, 2.5))
            i, new, _ = self._toward(a[:na], q)
            if self._edge(a[i], new, obstacles):
                a[na], pa[na] = new, i
                na += 1
                for _ in range(50):
                    j, step, reached = self._toward(b[:nb], new)
                    if not self._edge(b[j], step, obstacles):
                        break
                    b[nb], pb[nb] = step, j
                    nb += 1
                    if reached:
                        first, second = (a, pa, na), (b, pb, nb)
                        if swapped:
                            first, second = second, first
                        return self._join(first, second)
            a, b, pa, pb, na, nb = b, a, pb, pa, nb, na
            swapped = not swapped
        return []

    def _join(self, first, second):
        halves = []
        for nodes, parent, count in (first, second):
            k, half = count - 1, []
            while k >= 0:
                half.append(tuple(nodes[k]))
                k = parent[k]
            halves.append(half)
        return halves[0][::-1] + halves[1][1:]

    def reset(self, state, info):
        self.goal = tuple(state["goal"])
        self.path = self._connect(tuple(state["robot"]), self.goal, state["obstacles"])
"""
)

# A blocked step keeps its free part: the last of five even points before the
# first blocked one (none: nothing is added).
PARTIAL_RRT = RRT_ONCE.replace(
    """            i, new, _ = self._toward(nodes, q)
            if not self._edge(nodes[i], new, obstacles):
                continue
""",
    """            i, new, _ = self._toward(nodes, q)
            new = self._free_part(nodes[i], new, obstacles)
            if new is None:
                continue
""",
).replace(
    "    def _rrt(self, start, goal, obstacles):\n",
    """    def _free_part(self, a, b, obstacles):
        last = None
        for k in range(1, 6):
            p = (a[0] + (b[0] - a[0]) * k / 5, a[1] + (b[1] - a[1]) * k / 5)
            if not self._edge(a, p, obstacles):
                break
            last = p
        return last

    def _rrt(self, start, goal, obstacles):
""",
)

# The tree starts with nodes a fixed-offset loop put around the robot (no random
# draws: not a search) before the sampling loop grows it.
PREGROWN_RRT = RRT_ONCE.replace(
    """        nodes, parent = [start], [-1]
""",
    """        nodes, parent = [start], [-1]
        for dx, dy in ((0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06)):
            seed = (start[0] + dx, start[1] + dy)
            if self._edge(start, seed, obstacles):
                nodes.append(seed)
                parent.append(0)
""",
)

# Astra seed 24's way of planning, in the disc world: RRT-Connect over (x, y,
# angle) poses, trees inside `_Tree` objects held in a list, a grouped step limit
# (0.1 m of travel or 0.5 rad of turn, whichever binds), and a sampled target
# overwritten by the new node before the next checkpoint.
OBJECT_CONNECT = (
    RRT_POLICY_BASE.replace(
        "class GeneratedApproach:",
        """import numpy as np


class _Tree:
    def __init__(self, roots):
        self.n = len(roots)
        self.q = np.zeros((4000, 3))
        self.q[: self.n] = roots
        self.parent = [-1] * self.n

    def nearest(self, target):
        d = self.q[: self.n] - target
        d[:, 2] = (d[:, 2] + math.pi) % (2 * math.pi) - math.pi
        return int(np.argmin(d[:, 0] ** 2 + d[:, 1] ** 2 + 0.04 * d[:, 2] ** 2))

    def add(self, point, parent):
        self.q[self.n] = point
        self.parent.append(parent)
        self.n += 1
        return self.n - 1


class GeneratedApproach:""",
    )
    + """
    def _extend(self, tree, target, obstacles, index=None):
        if index is None:
            index = tree.nearest(target)
        source = tree.q[index]
        d = target - source
        d[2] = (d[2] + math.pi) % (2 * math.pi) - math.pi
        scale = max(math.hypot(d[0], d[1]) / 0.1, abs(d[2]) / 0.5)
        new = source + d / max(1.0, scale)
        new[2] = (new[2] + math.pi) % (2 * math.pi) - math.pi
        if not self._edge(tuple(source[:2]), tuple(new[:2]), obstacles):
            return None, False
        return tree.add(new, index), scale <= 1.0

    def _plan(self, start, goal, obstacles):
        trees = [_Tree([start]), _Tree([goal])]
        side = 0
        for _ in range(3000):
            active, other = trees[side], trees[1 - side]
            target = np.array([
                self.rng.uniform(0, 2.5),
                self.rng.uniform(0, 2.5),
                self.rng.uniform(-math.pi, math.pi),
            ])
            index, _ = self._extend(active, target, obstacles)
            if index is not None:
                target = active.q[index].copy()
                other_index = other.nearest(target)
                for _ in range(100):
                    step, reached = self._extend(other, target, obstacles, other_index)
                    if step is None:
                        break
                    other_index = step
                    if reached:
                        return self._join(trees, side, index, other_index)
            side = 1 - side
        return []

    def _join(self, trees, side, index, other_index):
        halves = []
        for tree, k in ((trees[side], index), (trees[1 - side], other_index)):
            half = []
            while k >= 0:
                half.append((float(tree.q[k][0]), float(tree.q[k][1])))
                k = tree.parent[k]
            halves.append(half)
        path = halves[0][::-1] + halves[1][1:]
        return path if side == 0 else path[::-1]

    def reset(self, state, info):
        self.goal = tuple(state["goal"])
        start = np.array([*state["robot"], 0.0])
        goal = np.array([*state["goal"], 0.0])
        self.path = self._plan(start, goal, state["obstacles"])
"""
)

# Grows from a random node, not the nearest one: a sampling planner the
# family does not describe.
RANDOM_TREE = RRT_ONCE.replace(
    "            i, new, _ = self._toward(nodes, q)\n",
    "            i = self.rng.randrange(len(nodes))\n"
    "            _, new, _ = self._toward([nodes[i]], q)\n",
)


def analyze(source: str):
    """Program, frozen bank and validation of one policy. Validation runs from
    the saved and reloaded bank (the saved file has no discovery audit)."""
    program, domain = PolicyProgram(source), DiscWorld()
    bank = discover_policy(program, domain, ((1, 0), (3, 1)), ((3, 100), (5, 101)))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "frozen.json"
        bank.save(path)
        reloaded = load_policy_bank(path)
    fingerprint = bank.fingerprint
    assert reloaded.fingerprint == fingerprint
    validation = validate_policy(program, domain, reloaded)
    assert reloaded.fingerprint == fingerprint
    return program, bank, validation


def tree_part(program, bank, text: str):
    """The part whose first line contains `text`."""
    (site,) = [s for s, i in program.sites.items() if text in i["source"]]
    return site, bank.parts[site], bank.audit["parts"][site]


class SingleTreeGroundingTest(unittest.TestCase):
    """Physical meaning and replay of the same independently fitted tree rule."""

    def test_single_tree_without_goal_binding_remains_unresolved(self):
        """Isolate the single tree's physical interpretation by reflecting its route."""
        domain, program = DiscWorld(), PolicyProgram(RRT_ONCE)
        site = next(
            s for s, info in program.sites.items() if "range(3000)" in info["source"]
        )
        # This seed gives the same start with different obstacle counts. Reflecting
        # about its x coordinate deliberately preserves the root but reverses motion.
        start = domain.reset((1, 100))[0]["robot"]
        rule = {
            "kind": "planar-rrt",
            "origin": [2 * start[0], 0],
            "axes": [[-1, 0], [0, 1]],
        }
        bank = discover_policy(
            program, domain, ((1, 100),), ((3, 100),), groundings={site: rule}
        )
        summary = validate_policy(program, domain, bank)["grounding_validation"][site]
        (verdict,) = summary["candidates"].values()
        self.assertEqual(
            (verdict["check1"], verdict["check2"]), ("supported", "unresolved")
        )
        record = summary["example"]
        self.assertEqual(record["root"]["expected"], record["root"]["mapped"])
        self.assertEqual(record["reason"], "missing_abstract_goal")

    def test_steering_limit_changes_the_regenerated_tree_at_the_same_seed(self):
        """Two step limits give different routes even with the random stream fixed."""
        program, domain, case = PolicyProgram(RRT_ONCE), DiscWorld(), (3, 100)
        site = next(
            s for s, info in program.sites.items() if "range(3000)" in info["source"]
        )
        mapping = replace(ONE_TREE.mapping, site=site)
        state, _ = domain.reset(case)
        start = tuple(state["robot"])
        ordinary = (
            run_episode(program, domain, case, capture=False)
            .calls[0]
            .plans_after["path"]
        )
        chart = AffineGrid((0, 0), ((1, 0), (0, 1)))
        # Only the fitted 0.1 rule is a Check 1 survivor. Substitute a second
        # limit here to check the candidate driver independently of discovery.
        results = []
        for cap in (0.1, 0.2):
            explanation = RrtExplanation(
                replace(ONE_TREE.spec, caps=(cap, cap)), mapping
            )
            proposal = find_proposal(program, explanation)
            self.assertIsNotNone(proposal)
            output = RrtOutput("path", explanation, proposal, (start,), (-1,), chart)
            regenerated = []
            replay = paired_rollout(
                program,
                domain,
                case,
                (0, site, 0),
                output,
                ordinary,
                state,
                [],
                EpisodeGrounding(domain).measure,
                on_rrt_replay=regenerated.append,
            )
            self.assertEqual(len(regenerated), 1)
            tree = regenerated[0][0]
            displacement = tree.points[0][1] - start
            self.assertAlmostEqual(np.linalg.norm(displacement), cap)
            results.append((replay, displacement / cap))
        fitted, first = results[0]
        larger, second = results[1]
        np.testing.assert_allclose(first, second)
        np.testing.assert_allclose(fitted["replacement"], ordinary)
        self.assertNotEqual(fitted["replacement"], larger["replacement"])
        self.assertNotEqual(fitted["rrt"]["proposals"], larger["rrt"]["proposals"])
        self.assertNotEqual(fitted["rrt"]["blocked"], larger["rrt"]["blocked"])

    def test_witness_excludes_pregrown_and_zero_length_edges(self):
        """Only a nonempty move along a newly admitted edge can certify steering."""
        domain, case = DiscWorld(), (0, 0)
        state, _ = domain.reset(case)
        root = np.asarray(state["robot"])
        parent = root + (0, 0.07)
        child = parent + (0.09, 0)
        tree = RrtReplay(ONE_TREE.spec, [[root, parent]], [[-1, 0]])
        tree.add(0, parent, 1)
        chart = AffineGrid((0, 0), ((1, 0), (0, 1)))
        trials = EpisodeGrounding(domain)
        entry = trials.measure(state)
        controls = [(0, 0), (0, 0.035), (0, 0.035)]
        path = Trajectory(
            [entry, *(trials.measure(domain.step(u)[0]) for u in controls)], controls
        )

        def check(model, trajectory):
            return check_environment(
                replace(model, abstract_goal=lambda n: n == tuple(state["goal"])),
                entry,
                [trajectory],
            )

        self.assertEqual(
            check(rrt_model(tree, chart, executed=True), path)["reason"],
            "witness_budget",
        )
        tree.add(0, child, 1)
        model = rrt_model(tree, chart, executed=True)
        route = witness_waypoints(tree, chart)
        # pylint: disable-next=protected-access
        probe = trials._approach_edge(model, route, case, 0)
        result = check(model, probe)
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual(len(result["witnesses"]), 1)
        certificate = result["witnesses"][0]
        np.testing.assert_allclose(certificate["abstract_endpoints"], [parent, child])
        self.assertGreater(len(certificate["controls"]), 1)
        self.assertEqual(
            check(rrt_model(tree, chart, executed=False), probe)["reason"],
            "witness_budget",
        )

    def test_proposal_binding_preserves_other_logic_and_refuses_escaping_values(self):
        """Only an isolated numerical calculation may be substituted."""
        source = RRT_ONCE.replace(
            "i, new, _ = self._toward(nodes, q)",
            "stamp = self.rng.random()\n"
            "            i, new, arrived = self._toward(nodes, q)",
        )
        writes_flag = source.replace(
            "nodes.append(new)", "self.flag = arrived\n            nodes.append(new)"
        )
        hidden_draw = source.replace(
            "near = nodes[i]", "self.rng.random()\n        near = nodes[i]"
        )
        for code, available in (
            (source, True),
            (writes_flag, False),
            (hidden_draw, False),
        ):
            program = PolicyProgram(code)
            site = next(
                s
                for s, info in program.sites.items()
                if "range(3000)" in info["source"]
            )
            explanation = replace(
                ONE_TREE, mapping=replace(ONE_TREE.mapping, site=site)
            )
            binding = find_proposal(program, explanation)
            self.assertEqual(binding is not None, available)
            if available:
                # The unrelated random draw remains in the sampler prefix.
                self.assertEqual((binding.first, binding.stop), (2, 3))

    def test_renamed_inline_proposal_in_a_helper_with_a_delayed_planning_call(self):
        """Source and cache bindings also work in an imported helper after reset."""
        # The planning site lives in another module. The sampler, cache and both
        # tree tables have different names, and the robot moves before planning.
        method = RRT_ONCE[
            RRT_ONCE.index("    def _rrt(") : RRT_ONCE.index("    def reset(")
        ]
        method = method.replace(
            "i, new, _ = self._toward(nodes, q)",
            """i = min(range(len(nodes)), key=lambda j: math.dist(nodes[j], q))
            p = nodes[i]
            scale = max(1.0, math.dist(q, p) / 0.1)
            new = tuple(v + (t - v) / scale for v, t in zip(p, q))""",
        )
        names = {"nodes": "vertices", "parent": "links", "q": "sample"}
        helper = "import math\n" + re.sub(
            r"\b(nodes|parent|q)\b", lambda m: names[m[0]], dedent(method)
        )
        source = "import planner\n" + RRT_POLICY_BASE.replace(
            "self.path", "self.waypoints"
        )
        source = source.replace(
            "def get_action(self, state):",
            """def get_action(self, state):
        if self.calls == 0:
            self.calls += 1
            return (0.01, 0.0)
        if self.calls == 1:
            self.calls += 1
            self.waypoints = planner._rrt(
                self, tuple(state["robot"]), self.goal, state["obstacles"]
            )""",
        )
        source += """
    def reset(self, state, info):
        self.calls = 0
        self.goal = tuple(state["goal"])
"""
        program, domain = (
            PolicyProgram(source, modules={"planner": helper}),
            DiscWorld(),
        )
        site = next(
            s for s, info in program.sites.items() if "range(3000)" in info["source"]
        )
        bank = discover_policy(program, domain, ((1, 0),), ((3, 100),))
        result = validate_policy(program, domain, bank)["grounding_validation"][site]
        self.assertEqual(result["check1_supported"], 1)
        self.assertEqual(result["example"]["reason"], "missing_abstract_goal")
        self.assertEqual(result["example"]["missing_actions"], [])
        self.assertEqual(result["example"]["call"], 2)

    def test_discarded_route_still_supplies_an_action_witness(self):
        """Native success alone gives no credit to an unbound route."""
        source = RRT_ONCE.replace("self.path = self._rrt", "self._rrt")
        program, domain = PolicyProgram(source), DiscWorld()
        bank = discover_policy(program, domain, ((0, 0),), ((0, 100),))
        result = validate_policy(program, domain, bank)
        self.assertTrue(result["episodes"][0]["solved"])
        (summary,) = result["grounding_validation"].values()
        self.assertEqual(summary["check1_supported"], 1)
        self.assertEqual(summary["example"]["status"], "unresolved")
        self.assertEqual(summary["example"]["reason"], "missing_abstract_goal")
        self.assertEqual(summary["example"]["missing_actions"], [])


class ConnectGroundingTest(unittest.TestCase):
    """Physical and counterfactual tests of the independently grown pair of trees."""

    @unittest.skipUnless(importlib.util.find_spec("kinder"), "KinDER is not installed")
    def test_motion2d_controller_and_native_goal(self):
        """Run the KinDER episode and reproduce its edge witness from reset."""
        root = Path(__file__).resolve().parents[2]
        program = PolicyProgram(
            (root / "examples/planningness/motion2d_connect.py").read_text()
        )
        config = yaml.safe_load(
            (
                root / "experiments/conf/environment/motion2d_generalized.yaml"
            ).read_text()
        )
        domain = KinderDomain(config)
        case = (0, 100)
        bank = discover_policy(program, domain, ((0, 0), (0, 1)), (case,))
        site = next(
            s
            for s, info in program.sites.items()
            if "for turn in range" in info["source"]
        )
        validation = validate_policy(program, domain, bank)
        self.assertEqual(
            validation["grounding_validation"][site]["check1_supported"], 1
        )
        self.assertEqual(len(validation["episodes"]), 1)
        episode = validation["episodes"][0]
        (run,) = (r for r in episode["runs"] if r["site"] == site)
        (candidate,) = run["explanations"].values()
        result = candidate["environment"]
        self.assertTrue(episode["solved"])
        self.assertEqual(episode["steps"], 72)
        self.assertEqual(result["reason"], "goal_mismatch")
        self.assertTrue(result["goal"]["counterexample"]["task"])
        (witness,) = result["witnesses"]
        first, last = witness["interval"]
        trajectory = next(
            t
            for t in episode["environment_trials"]["trajectories"]
            if t["source"] == witness["trajectory"]
        )
        state, _ = domain.reset(case)
        positions = [domain.robot_xy(state)]
        for action in trajectory["controls"][:last]:
            state, _, _ = domain.step(action)
            positions.append(domain.robot_xy(state))
        np.testing.assert_allclose(
            [positions[first], positions[last]],
            witness["abstract_endpoints"],
            atol=1e-9,
            rtol=0,
        )

    def test_declared_four_coordinate_domain_runs_the_same_check(self):
        """All four physical coordinates participate in the check."""

        class FourAxisWorld(DiscWorld):
            """Two independent slider axes accompany the moving base."""

            def reset(self, case):
                _, info = super().reset(case)
                self.state["robot"].extend((0.1, 0.2))
                self.state["goal"].extend((0.4, 0.6))
                return self.copy_state(self.state), info

            @staticmethod
            def grounding_observation(state):
                """Read the base and both slider positions."""
                return tuple(state["robot"])

            def step(self, action):
                point = [
                    x + max(-0.035, min(0.035, u))
                    for x, u in zip(self.state["robot"], action, strict=True)
                ]
                if self._free(*point[:2]):
                    self.state["robot"] = point
                return self.copy_state(self.state), self.task_goal(self.state), False

            @staticmethod
            def witness_proposals(_case, _interpretations):
                return ()

        source = RRT_CONNECT.replace(
            "(self.rng.uniform(0, 2.5), self.rng.uniform(0, 2.5))",
            "tuple(self.rng.uniform(0, 2.5) for _ in range(4))",
        ).replace(
            "(near[0] + (q[0] - near[0]) * s, near[1] + (q[1] - near[1]) * s)",
            "tuple(a + (b - a) * s for a, b in zip(near, q))",
        )
        first, last = source.index("        x, y = "), source.index("    def _connect")
        source = (
            source[:first]
            + (
                '        q = state["robot"]\n'
                "        while self.path and math.dist(self.path[0], q) < 0.02:\n"
                "            self.path.pop(0)\n"
                "        target = self.path[0] if self.path else self.goal\n"
                "        return tuple(b - a for a, b in zip(q, target))\n\n"
            )
            + source[last:]
        )
        program, domain = PolicyProgram(source), FourAxisWorld()
        site = next(
            s for s, i in program.sites.items() if "for turn in range" in i["source"]
        )
        rule = {"kind": "configuration-rrt", "dimensions": 4}
        bank = discover_policy(
            program, domain, ((1, 0), (3, 1)), ((3, 100),), groundings={site: rule}
        )
        before = bank.fingerprint
        report = validate_policy(program, domain, bank)["grounding_validation"][site]
        self.assertEqual(before, bank.fingerprint)
        self.assertEqual(report["check2_supported"], 1)
        example = report["example"]
        self.assertEqual(len(example["root"]["expected"]), 4)
        self.assertEqual(example["missing_actions"], [])
        self.assertEqual(example["status"], "supported")

        # The same physical task exposing only two axes cannot certify the full node.
        class IncompleteObservation(FourAxisWorld):
            """Expose just the base position of the four-axis system."""

            grounding_observation = staticmethod(DiscWorld.robot_xy)

        incomplete = validate_policy(program, IncompleteObservation(), bank)[
            "grounding_validation"
        ][site]
        self.assertEqual(incomplete["check2_supported"], 0)
        self.assertEqual(incomplete["example"]["status"], "unresolved")

    def test_unjoined_trees_can_witness_steering(self):
        """A real steering segment suffices even when no path joins the trees."""
        source = RRT_CONNECT.replace("range(2000)", "range(60)").replace(
            "if not self._edge(b[0][j], step, obstacles):",
            "if len(obstacles) == 5 or not self._edge(b[0][j], step, obstacles):",
        )
        program, domain = PolicyProgram(source), DiscWorld()
        site = next(
            s for s, i in program.sites.items() if "for turn in range" in i["source"]
        )
        bank = discover_policy(program, domain, ((1, 0), (3, 1)), ((5, 101),))
        summary = validate_policy(program, domain, bank)["grounding_validation"][site]
        (result,) = summary["candidates"].values()
        self.assertEqual(
            (result["check1"], result["check2"]), ("supported", "supported")
        )
        self.assertEqual(summary["example"]["missing_actions"], [])

    def test_renamed_steering_and_start_in_the_second_tree(self):
        """Bind both argument orders and freeze the second tree as the physical start."""
        # Swap physical roles and reverse the returned chain for the same controller.
        source = RRT_CONNECT.replace(
            "([start], [-1]), ([goal], [-1])", "([goal], [-1]), ([start], [-1])"
        )
        source = source.replace(
            "return self._join(trees)", "return self._join(trees)[::-1]"
        )
        source = (
            source.replace("_toward(self, nodes, q)", "advance(self, q, nodes)")
            .replace("self._toward(a[0], q)", "self.advance(q, a[0])")
            .replace("self._toward(b[0], new)", "self.advance(new, b[0])")
            .replace(
                "for _ in range(50):",
                "attempts = 0\n            while attempts < 50:\n"
                "                attempts += 1",
            )
        )
        program, domain = PolicyProgram(source), DiscWorld()
        site = next(
            s for s, i in program.sites.items() if "for turn in range" in i["source"]
        )
        bank = discover_policy(program, domain, ((1, 0), (3, 1)), ((5, 101),))
        report = validate_policy(program, domain, bank)["grounding_validation"][site]
        self.assertEqual(report["combined_supported"], 1)
        goal = report["example"]["goal"]
        self.assertEqual(goal["search_goals"], [goal["projected"]])
        self.assertEqual(report["example"]["missing_actions"], [])
        self.assertEqual(
            set(bank.parts[site]["grounding"]["start_trees"].values()), {1}
        )

        # A helper which also advances the RNG must stay live on ordinary executions.
        unsafe = source.replace(
            "near = nodes[i]", "self.rng.random()\n        near = nodes[i]"
        )
        changed = PolicyProgram(unsafe)
        changed_site = next(
            s for s, i in changed.sites.items() if "for turn in range" in i["source"]
        )
        e = bank.parts[site]["explanations"][0]
        self.assertIsNone(
            find_proposal(
                changed, replace(e, mapping=replace(e.mapping, site=changed_site))
            )
        )

    def test_reflected_route_changes_the_native_verdict(self):
        """A wrong coordinate map preserves the connection and defeats task success."""
        program, domain = PolicyProgram(RRT_CONNECT), DiscWorld()
        site = next(
            s for s, i in program.sites.items() if "for turn in range" in i["source"]
        )
        x = domain.reset((1, 100))[0]["robot"][0]
        rule = {"kind": "planar-rrt", "origin": [2 * x, 0], "axes": [[-1, 0], [0, 1]]}
        bank = discover_policy(
            program, domain, ((1, 100), (4, 100)), ((3, 100),), groundings={site: rule}
        )
        summary = validate_policy(program, domain, bank)["grounding_validation"][site]
        (result,) = summary["candidates"].values()
        self.assertEqual(
            (result["check1"], result["check2"]), ("supported", "rejected")
        )
        record = summary["example"]
        self.assertEqual(record["root"]["mapped"], record["root"]["expected"])
        self.assertEqual(record["reason"], "target_mismatch")
        self.assertNotIn(record["goal"]["projected"], record["goal"]["search_goals"])

    def test_different_limits_change_both_trees_under_the_same_sampler(self):
        """Both halves use the candidate's steering limit before the controller runs."""
        program, domain, case = PolicyProgram(RRT_CONNECT), DiscWorld(), (3, 100)
        site = next(
            s for s, i in program.sites.items() if "for turn in range" in i["source"]
        )
        state, _ = domain.reset(case)
        mapping = RrtMapping(
            site, ("trees[0][0]", "trees[1][0]"), ("trees[0][1]", "trees[1][1]"), "q"
        )
        ordinary = (
            run_episode(program, domain, case, capture=False)
            .calls[0]
            .plans_after["path"]
        )
        chart = AffineGrid((0, 0), ((1, 0), (0, 1)))
        trials = []
        for cap in (0.1, 0.2):
            candidate = RrtExplanation(
                replace(TWO_TREES.spec, caps=(cap, cap)), mapping
            )
            binding = find_proposal(program, candidate)
            self.assertIsInstance(binding, ConnectBinding)
            output = RrtOutput(
                "path",
                candidate,
                binding,
                (tuple(state["robot"]),),
                (-1,),
                chart,
                (tuple(state["goal"]),),
                (-1,),
            )
            captured = []
            result = paired_rollout(
                program,
                domain,
                case,
                (0, site, 0),
                output,
                ordinary,
                state,
                [],
                EpisodeGrounding(domain).measure,
                on_rrt_replay=captured.append,
            )
            self.assertEqual(len(captured), 1)
            tree = captured[0][0]
            for points in tree.points:
                self.assertAlmostEqual(math.dist(points[0], points[1]), cap)
            t, i, u, j = tree.meeting
            np.testing.assert_allclose(tree.points[t][i], tree.points[u][j])
            trials.append(result)
        self.assertEqual(trials[0]["rrt"]["extend_proposals"], 1)
        np.testing.assert_allclose(trials[0]["replacement"], ordinary)
        self.assertNotEqual(trials[0]["replacement"], trials[1]["replacement"])
        self.assertNotEqual(
            trials[0]["rrt"]["connect_proposals"], trials[1]["rrt"]["connect_proposals"]
        )

    def test_goal_side_action_runs_toward_its_root_and_root_role_is_frozen(self):
        """A goal-side witness follows the execution direction back towards its root."""
        spec = replace(TWO_TREES.spec, caps=(0.1, 0.1))
        chart = AffineGrid((0, 0), ((1, 0), (0, 1)))
        domain = DiscWorld()
        state, _ = domain.reset((0, 0))
        root = np.asarray(state["robot"])
        end = root + (0.07, 0)
        goal = root + (0.14, 0)
        trial = EpisodeGrounding(domain)
        trial.capture_input(state)
        trial.observe(state, None)
        # Slot 1 holds the physical start. Slot 0 grows backwards from the goal.
        tree = RrtReplay(spec, [[goal], [root]])
        tree.add(0, end, 0)
        tree.add(0, end, 1)
        model = rrt_model(tree, chart, executed=True, start_tree=1)
        a, b = model.project(end), model.project(goal)
        self.assertTrue(model.permits("steer", a, b))
        self.assertFalse(model.permits("steer", b, a))
        self.assertFalse(model.permits("steer", a, a))
        controls = [(0.035, 0)] * 4
        path = Trajectory(
            [trial.entry, *(trial.measure(domain.step(c)[0]) for c in controls)],
            controls,
        )
        result = check_environment(
            model,
            trial.entry,
            [path],
        )
        self.assertEqual(result["reason"], "target_mismatch")
        self.assertEqual(result["goal"]["search_goals"], [model.project(goal)])
        self.assertEqual(result["goal"]["projected"], model.project(state["goal"]))
        self.assertEqual(result["witnesses"][0]["interval"], [2, 4])

        rule = {"kind": "planar-rrt", "origin": chart.origin, "axes": chart.axes}
        sides = {}
        pair = {"id": (TWO_TREES, tree)}
        self.assertEqual(
            trial.check(rule, pair, start_trees=sides)["id"]["reason"],
            "rrt_start_tree_unavailable",
        )
        trial.check(rule, pair, start_trees=sides, development=True)
        self.assertEqual(sides, {"id": 1})
        swapped = RrtReplay(spec, [[root], [goal]])
        outcome = trial.check(rule, {"id": (TWO_TREES, swapped)}, start_trees=sides)[
            "id"
        ]
        self.assertEqual(
            (outcome["status"], outcome["reason"]), ("rejected", "root_mismatch")
        )
        self.assertEqual(sides, {"id": 1})

    def test_a_blocked_connection_and_a_partial_step_do_not_make_a_meeting(self):
        """Reaching the active tip requires admission of the whole final step."""
        spec = replace(TWO_TREES.spec, partial=True)
        chart = AffineGrid((0, 0), ((1, 0), (0, 1)))
        e = RrtExplanation(spec, TWO_TREES.mapping)
        driver = RrtTrial(
            RrtOutput("path", e, None, ((0, 0),), (-1,), chart, ((2, 0),), (-1,))
        )
        env = {"a": [(0, 0)], "b": [(2, 0)], "pa": [-1], "pb": [-1], "q": (1, 0)}
        i, point, _ = driver.propose(env, 1, "extend", env["a"], env["q"])
        env["a"].append(point)
        env["pa"].append(i)
        j, _, reached = driver.propose(env, 1, "connect", env["b"], point)
        self.assertTrue(reached)
        driver.sync(env)  # the policy refused the full step
        self.assertIsNone(driver.engine.meeting)
        j, _, _ = driver.propose(env, 1, "connect", env["b"], point)
        env["b"].append((1.5, 0))
        env["pb"].append(j)
        driver.sync(env)
        self.assertIsNone(driver.engine.meeting)
        self.assertEqual(driver.engine.shortened, 1)
        self.assertIsNone(on_tree_path([(0, 0), (1, 0), (2, 0)], driver.engine))

    def test_goal_side_steer_can_cross_the_angle_seam(self):
        """A short angular edge is admissible across the wrap boundary."""
        spec = RrtSpec(
            2, "alternate", (1, 1, 1), (2,), "max", (0.1, 0.1, 0.1), wrap_new=True
        )
        parent, child = (1, 1, math.pi - 0.02), (1, 1, -math.pi + 0.02)
        tree = RrtReplay(spec, [[(0, 0, 0)], [parent]])
        tree.add(1, np.asarray(child), 0)
        model = rrt_model(tree, ConfigurationChart(3), executed=True)
        self.assertTrue(
            model.permits("steer", model.project(child), model.project(parent))
        )
        self.assertFalse(
            model.permits("steer", model.project(parent), model.project(child))
        )
        self.assertEqual(
            model.project((1, 1, -math.pi)), model.project((1, 1, math.pi))
        )


class DiscWorldPoliciesTest(unittest.TestCase):
    """Three tiny sampling planners, analyzed like any other policy."""

    @classmethod
    def setUpClass(cls):
        cls.once = analyze(RRT_ONCE)
        cls.connect = analyze(RRT_CONNECT)
        cls.arrays = analyze(ARRAY_CONNECT)
        cls.random_tree = analyze(RANDOM_TREE)
        cls.partial = analyze(PARTIAL_RRT)
        cls.pregrown = analyze(PREGROWN_RRT)
        cls.objects = analyze(OBJECT_CONNECT)

    def test_rrt_planned_once_is_explained(self):
        """One explanation: the target is `q`, steps are at most 0.1 long."""
        program, bank, validation = self.once
        site, part, audit = tree_part(program, bank, "for _ in range(3000)")
        self.assertEqual(part["status"], "search")
        (explanation,) = part["explanations"]
        self.assertEqual(explanation.mapping.target, "q")
        self.assertEqual(explanation.spec.norm, "round")
        self.assertEqual(explanation.spec.caps, (0.1, 0.1))
        # Calling the new node the "target" fits too, but never tests the limit.
        self.assertGreater(audit["rrt_step_limit_untested"], 0)
        self.assertEqual(
            validation["bank_validation"][site], {explanation.identifier: "supported"}
        )

        physical = validation["grounding_validation"][site]
        self.assertEqual(
            physical["candidates"][explanation.identifier]["combined"], "unresolved"
        )
        for episode in validation["episodes"]:
            (run,) = (r for r in episode["runs"] if r["site"] == site)
            result = run["explanations"][explanation.identifier]["environment"]
            self.assertEqual(result["reason"], "missing_abstract_goal")
            self.assertEqual(result["attributed_policy_work"], 0)
            self.assertEqual(result["root"]["mapped"], result["root"]["expected"])
            self.assertEqual(result["required_actions"], ["steer"])
            (witness,) = result["witnesses"]
            first, last = witness["interval"]
            self.assertGreater(last, first)
            a, b = witness["abstract_endpoints"]
            self.assertGreater(math.dist(a, b), 0)
            self.assertLessEqual(math.dist(a, b), 0.1 + 1e-9)
            # Re-execute the certificate from the actual reset, including its prefix.
            history = next(
                t
                for t in episode["environment_trials"]["trajectories"]
                if t["source"] == witness["trajectory"]
            )
            self.assertEqual(history["controls"][first:last], witness["controls"])
            domain = DiscWorld()
            state, _ = domain.reset(episode["case"])
            positions = [state["robot"]]
            for control in history["controls"][:last]:
                state, _, _ = domain.step(control)
                positions.append(state["robot"])
            np.testing.assert_allclose(
                [positions[first], positions[last]], [a, b], atol=1e-9, rtol=0
            )
            self.assertNotIn("task_execution", result)

    def test_rrt_planned_once_plans_at_reset_only(self):
        """One searching decision per episode, counted in nodes."""
        _, _, validation = self.once
        summary = validation["summary"]
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["units"], ["node"])
        for episode in validation["episodes"]:
            program_row = episode["accounting"]["program"]
            self.assertEqual(program_row["searching_decisions"], 1)
            self.assertEqual(program_row["decisions"][0]["call"], 0)
            self.assertGreater(program_row["decisions"][0]["squares"], 0)

    def test_rrt_connect_is_explained_with_two_trees(self):
        """Trees swap roles every pass, and every search ends with the trees met."""
        program, bank, validation = self.connect
        site, part, _ = tree_part(program, bank, "for turn in range(2000)")
        self.assertEqual(part["status"], "search")
        (explanation,) = part["explanations"]
        self.assertEqual(explanation.spec.trees, 2)
        self.assertEqual(explanation.spec.turns, "alternate")
        self.assertEqual(part["grounding"]["start_trees"], {explanation.identifier: 0})
        self.assertEqual(
            validation["grounding_validation"][site]["candidates"][
                explanation.identifier
            ]["combined"],
            "supported",
        )
        runs = [
            r for e in validation["episodes"] for r in e["runs"] if r["site"] == site
        ]
        self.assertTrue(runs)
        self.assertTrue(all(r["status"] == "supported" for r in runs))
        self.assertTrue(all(r["reached_goal"] for r in runs))
        for run in runs:
            env = run["explanations"][explanation.identifier]["environment"]
            self.assertEqual(env["status"], "supported")
            self.assertEqual(env["goal"]["search_goals"], [env["goal"]["projected"]])
            self.assertEqual(env["attributed_policy_work"], 0)
            self.assertEqual(env["required_actions"], ["steer"])
            self.assertEqual(len(env["witnesses"]), 1)
            witness = env["witnesses"][0]
            self.assertIn(witness["candidate_edge"]["tree"], (0, 1))
            self.assertTrue(witness["controls"])

    def test_rrt_connect_in_swapped_numpy_arrays_is_explained(self):
        """Arrays with counters, variables swapped every pass: the same
        explanation as the list version, read through `na` and `nb`."""
        program, bank, validation = self.arrays
        site, part, _ = tree_part(program, bank, "for turn in range(2000)")
        self.assertEqual(part["status"], "search")
        (explanation,) = part["explanations"]
        self.assertEqual(explanation.spec.turns, "alternate")
        self.assertEqual(explanation.spec.caps, (0.1, 0.1))
        self.assertEqual(explanation.mapping.counts, ("na", "nb"))
        self.assertEqual(
            validation["grounding_validation"][site]["candidates"][
                explanation.identifier
            ]["combined"],
            "supported",
        )
        runs = [
            r for e in validation["episodes"] for r in e["runs"] if r["site"] == site
        ]
        self.assertTrue(runs)
        self.assertTrue(all(r["status"] == "supported" for r in runs))
        self.assertTrue(all(r["reached_goal"] for r in runs))

        self.assertTrue(validation["summary"]["complete"])

    def test_connect_witnesses_and_replays_add_zero_policy_effort(self):
        """Compare held-out policy accounting with Check 2 enabled and disabled."""
        program, _, with_check = self.connect
        domain = DiscWorld()
        bank = discover_policy(
            program, domain, ((1, 0), (3, 1)), ((3, 100), (5, 101)), groundings={}
        )
        without_check = validate_policy(program, domain, bank)
        for a, b in zip(with_check["episodes"], without_check["episodes"], strict=True):
            self.assertEqual(a["case"], b["case"])
            self.assertEqual(a["accounting"], b["accounting"])
            self.assertEqual(a["environment_trials"]["attributed_policy_work"], 0)

    def test_a_plan_from_a_tree_is_witnessed_by_moving_a_node(self):
        """In one held-out episode a node on the stored path is moved: the edited
        plan lies on the edited path, and that plan alone carries the changed
        move. In the other the trees met in their first pass, so no node could
        be moved at a checkpoint: unresolved, never zero."""
        program, bank, validation = self.connect
        _, part, _ = tree_part(program, bank, "for turn in range(2000)")
        self.assertEqual(
            part["plan_rules"], [{"attribute": "path", "readout": TREE_READOUT}]
        )
        statuses = sorted(
            v["causal_status"] for e in validation["episodes"] for v in e["versions"]
        )
        self.assertEqual(statuses, ["supported", "unresolved"])
        (chain,) = [
            c
            for e in validation["episodes"]
            for v in e["versions"]
            for c in v["chains"]
            if c["status"] == "supported"
        ]
        self.assertTrue(
            all(p["edit"]["operation"] == "move_node" for p in chain["probes"])
        )
        mean = validation["summary"]["mean"]
        self.assertEqual(mean["followed_plan_share"], 0.5)
        self.assertEqual(mean["followed_plan_share_max"], 1.0)

    def test_blocked_steps_that_keep_their_free_part_are_explained(self):
        """The fitted explanation keeps the free part of blocked steps, and every
        held-out run is supported, with whole steps testing the step limit at
        least as often as steps are read short."""
        program, bank, validation = self.partial
        site, part, _ = tree_part(program, bank, "for _ in range(3000)")
        self.assertEqual(part["status"], "search")
        (explanation,) = part["explanations"]
        self.assertTrue(explanation.spec.partial)
        result = validation["grounding_validation"][site]
        self.assertEqual(result["example"]["reason"], "missing_abstract_goal")
        self.assertEqual(result["example"]["missing_actions"], [])
        self.assertEqual(explanation.spec.caps, (0.1, 0.1))
        runs = [
            r for e in validation["episodes"] for r in e["runs"] if r["site"] == site
        ]
        self.assertTrue(runs)
        self.assertTrue(all(r["status"] == "supported" for r in runs))
        self.assertTrue(validation["summary"]["complete"])

    def test_a_tree_seeded_before_the_loop_is_explained(self):
        """The sampling loop starts from a tree that already holds the seeds; the
        seeding loop draws no random numbers, so it is not taken for a search."""
        program, bank, validation = self.pregrown
        site, part, _ = tree_part(program, bank, "for _ in range(3000)")
        self.assertEqual(part["status"], "search")
        result = validation["grounding_validation"][site]
        self.assertEqual(result["example"]["reason"], "missing_abstract_goal")
        self.assertEqual(result["example"]["missing_actions"], [])
        _, seeding, audit = tree_part(program, bank, "for dx, dy in")
        self.assertNotEqual(seeding["status"], "search")
        self.assertEqual(audit["random_passes"], 0)
        runs = [
            r for e in validation["episodes"] for r in e["runs"] if r["site"] == site
        ]
        self.assertTrue(runs)
        self.assertTrue(all(r["status"] == "supported" for r in runs))
        self.assertTrue(validation["summary"]["complete"])

    def test_a_tree_in_objects_with_an_overwritten_target_is_explained(self):
        """Astra seed 24's style: the trees are read inside the helper objects,
        the target is its first value in each pass, the step limit groups x
        and y apart from the angle; every held-out run is supported."""
        program, bank, validation = self.objects
        site, part, _ = tree_part(program, bank, "for _ in range(3000)")
        self.assertEqual(part["status"], "search")
        specs = {e.spec for e in part["explanations"]}
        self.assertTrue(specs)
        for explanation in part["explanations"]:
            self.assertEqual(explanation.mapping.target, "target@0")
            self.assertEqual(
                set(explanation.mapping.nodes), {"trees[0].q", "trees[1].q"}
            )
            self.assertEqual(explanation.spec.groups, ((0, 1), (2,)))
            self.assertEqual(explanation.spec.caps, (0.1, 0.1, 0.5))
        runs = [
            r for e in validation["episodes"] for r in e["runs"] if r["site"] == site
        ]
        self.assertTrue(runs)
        self.assertTrue(all(r["status"] == "supported" for r in runs))
        self.assertTrue(validation["summary"]["complete"])

    def test_a_tree_grown_from_random_nodes_is_unknown_not_zero(self):
        """Tree shapes and steps heading for the target, but no nearest-node
        weights make the random parents nearest: totals withheld."""
        program, bank, validation = self.random_tree
        _, part, audit = tree_part(program, bank, "for _ in range(3000)")
        self.assertEqual(part["status"], "no_explanation")
        self.assertGreater(audit["rrt_aimed_steps"], 0)
        self.assertFalse(validation["summary"]["complete"])
        self.assertIsNone(validation["summary"]["mean"]["planning_rate"])


if __name__ == "__main__":
    unittest.main()
