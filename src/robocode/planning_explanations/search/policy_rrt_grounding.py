"""Execute an RRT candidate inside the policy's own sampling loop.

The candidate supplies the nearest parent and bounded step. The live policy samples
targets, tests the new edges, stops, and constructs the route its controller receives.
Only the entry tree and development bindings are inputs from the ordinary trace.
"""

import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .policy_causality import replace_waypoints
from .policy_grounding import ActionModel, GoalNodes
from .policy_rrt import (
    DIMENSIONS,
    REACH,
    RrtExplanation,
    RrtReplay,
    _close,
    _order,
    _wrap,
)
from .policy_rrt_plans import on_tree_path, tree_path
from .policy_rrt_proposals import (
    ConnectBinding,
    ProposalBinding,
    SteeringCall,
    find_proposal,
)
from .policy_runner import (
    PolicyProgram,
    intercept_plan_write,
    plan_points,
)
from .selectors import path_steps

if TYPE_CHECKING:
    from .policy_grounding_adapters import AffineGrid

RRT_RULES = ("planar-rrt", "configuration-rrt")

__all__ = [
    "RRT_RULES",
    "ConfigurationChart",
    "ConnectBinding",
    "NoTreeConnection",
    "ProposalBinding",
    "RrtOutput",
    "RrtTrial",
    "admitted_edges",
    "configuration",
    "find_proposal",
    "rrt_model",
    "rrt_output",
    "run_rrt_call",
    "start_root",
    "witness_routes",
    "witness_waypoints",
]


class NoTreeConnection(ValueError):
    """The replay ended before an accepted step joined the two candidate trees."""


@dataclass(frozen=True)
class ConfigurationChart:
    """The domain observes and controls the same full coordinates as the planner."""

    dimensions: int

    def __post_init__(self) -> None:
        if not isinstance(self.dimensions, int) or self.dimensions not in DIMENSIONS:
            raise ValueError("Invalid RRT configuration dimension")

    def coordinates(self, point) -> tuple:
        """Read every coordinate from the domain's physical observation."""
        if len(point) != self.dimensions or not all(math.isfinite(x) for x in point):
            raise ValueError(
                "The physical readout must supply every declared RRT coordinate"
            )
        return tuple(map(float, point))

    def point(self, *node) -> tuple:
        """Materialize a complete configuration waypoint for the controller."""
        return self.coordinates(node)


def _live(values: dict, path: str):
    name, steps = path_steps(path)
    value = values[name]
    for kind, key in steps:
        value = value[key] if kind == "item" else getattr(value, str(key))
    return value


def _readout(points, engine: RrtReplay) -> bool:
    if not points:
        return False
    # A policy can append its continuous target even when the last node is there.
    route = (
        points[:-1] if len(points) > 1 and _close(points[-1], points[-2]) else points
    )
    return on_tree_path(route, engine) is not None


@dataclass(frozen=True)
class RrtOutput:
    """A frozen proposal and cache binding, instantiated with this call's entry tree."""

    attribute: str
    explanation: RrtExplanation
    proposal: ProposalBinding | ConnectBinding
    initial_points: tuple
    initial_parents: tuple
    chart: "AffineGrid | ConfigurationChart"
    other_points: tuple = ()
    other_parents: tuple = ()
    start_tree: int = 0

    def variant(self, program: PolicyProgram) -> PolicyProgram:
        """Compile the policy with a proposal callback at the bound site."""

        def patch(site, loop) -> None:
            if site == self.explanation.mapping.site:
                self.proposal.patch(loop, site)

        return PolicyProgram(
            program.source,
            program.class_name,
            {name: m.source for name, m in program.modules.items()},
            loop_patch=patch,
        )


def rrt_output(
    grounding, call, pair, chart, development, after=None
) -> RrtOutput | None:
    """Bind one attributable route and the initial tree for a paired execution."""
    explanation, engine = pair
    driver = grounding.get("proposals", {}).get(explanation.identifier)
    if driver is None:
        return None
    cached = call.plans_after
    dimension = len(engine.weights)
    if dimension > 3 and after is not None:
        # Inspect larger waypoint caches only for this explicitly declared model.
        cached = {
            name: points
            for name, value in vars(after).items()
            if (points := plan_points(value, (dimension,))) is not None
        }
    if development:
        names = grounding.setdefault("rrt_outputs", {}).setdefault(
            explanation.identifier, []
        )
        for name, points in cached.items():
            if name not in names and _readout(points, engine):
                names.append(name)
    matches = [
        name
        for name in grounding.get("rrt_outputs", {}).get(explanation.identifier, ())
        if _readout(cached.get(name), engine)
    ]
    if len(matches) != 1:
        return None
    n = engine.initial[0]
    other_points: tuple = ()
    other_parents: tuple = ()
    binding: ProposalBinding | ConnectBinding
    if explanation.spec.trees == 2:
        binding = ConnectBinding(
            **{phase: SteeringCall(**args) for phase, args in driver.items()}
        )
        start_tree = grounding.get("start_trees", {}).get(
            explanation.identifier, grounding["rule"].get("start_tree")
        )
        if start_tree is None:
            return None
        m = engine.initial[1]
        other_points = tuple(tuple(map(float, p)) for p in engine.points[1][:m])
        other_parents = tuple(map(int, engine.links[1][:m]))
    else:
        binding = ProposalBinding(**driver)
        start_tree = 0
    return RrtOutput(
        matches[0],
        explanation,
        binding,
        tuple(tuple(map(float, p)) for p in engine.points[0][:n]),
        tuple(map(int, engine.links[0][:n])),
        chart,
        other_points,
        other_parents,
        start_tree,
    )


class RrtTrial:
    """Grow a fresh candidate tree. Only the candidate branch can admit its proposals."""

    def __init__(self, output: RrtOutput) -> None:
        self.mapping = output.explanation.mapping
        trees, parents = [output.initial_points], [output.initial_parents]
        if output.explanation.spec.trees == 2:
            trees.append(output.other_points)
            parents.append(output.other_parents)
        self.engine = RrtReplay(output.explanation.spec, trees, parents)
        self.order = list(range(len(trees)))
        self.pending: tuple | None = None
        self.finished = False
        self.visit = 0
        self.tip: tuple[int, int] | None = None
        self.connect_attempts = 0

    def sync(self, values: dict) -> None:
        """Read candidate-branch admissions, tracking either stable or swapped slots."""
        engine = self.engine
        slots = []
        for node_path, parent_path, counter in self.mapping.slots:
            points, links = _live(values, node_path), _live(values, parent_path)
            count = _live(values, counter) if counter else len(points)
            if not isinstance(count, (int, np.integer)) or isinstance(count, bool):
                raise ValueError("The live tree size must be an integer")
            if not 0 < count <= min(len(points), len(links)) or (
                not counter and len(links) != count
            ):
                raise ValueError("Malformed candidate tree storage")
            observed = np.asarray(points[:count], dtype=float)
            if observed.shape != (count, len(engine.weights)):
                raise ValueError("Malformed candidate point")
            slots.append(
                (observed, np.asarray([-1 if v is None else v for v in links[:count]]))
            )
        order = _order(slots, engine.holds, self.order)
        if order is None:
            raise ValueError("The candidate tree or its entry was not reproduced")
        self.order = order
        for tree, slot in enumerate(order):
            points, parents = slots[slot]
            size = engine.sizes[tree]
            if len(points) == size:
                continue
            if (
                self.pending is None
                or self.pending[0] != tree
                or len(points) != size + 1
            ):
                raise ValueError("Tree growth outside the candidate proposal")
            _, parent, full, reached, phase = self.pending
            point = points[size]
            if parents[size] != parent or not np.all(np.isfinite(point)):
                raise ValueError(
                    "The stored edge did not use the candidate parent and point"
                )
            shortened = not _close(point, full)
            if shortened and not (
                engine.spec.partial and engine.short_of(tree, parent, full, point)
            ):
                raise ValueError(
                    "The stored edge did not use the candidate steering step"
                )
            engine.shortened += shortened
            engine.add(tree, point, parent)
            if phase == "extend":
                self.tip = (tree, size)
            else:
                engine.connect += 1
                if reached and not shortened:
                    assert self.tip is not None
                    engine.meeting = (*self.tip, tree, size)
                    engine.done = True
        self.pending = None

    def propose(self, values, visit, phase="extend", nodes=None, target=None) -> tuple:
        """Steer from the scheduled tree toward a fresh sample or the active tip."""
        self.sync(values)
        engine = self.engine
        tree = (visit - 1) % 2 if engine.spec.turns == "alternate" else 0
        if engine.done:
            raise ValueError("Candidate sampling continued past the tree meeting")
        if phase == "extend":
            if visit <= self.visit:
                raise ValueError("Multiple active proposals in one RRT pass")
            self.tip, self.visit = None, visit
            expected = _live(values, self.mapping.target.split("@")[0])
            engine.samples += 1
        else:
            if visit != self.visit or self.tip is None:
                raise ValueError(
                    "Connect requires an admitted tip from the current pass"
                )
            active, index = self.tip
            expected = engine.points[active][index]
            tree = 1 - active
            self.connect_attempts += 1
        if nodes is None:
            nodes = _live(values, self.mapping.nodes[0])
        else:
            current = engine.points[tree][: engine.sizes[tree]]
            if (
                np.shape(nodes) != current.shape
                or np.shape(target) != engine.caps.shape
                or not _close(nodes, current)
                or not _close(target, expected)
            ):
                raise ValueError(
                    "The steering inputs disagree with the scheduled tree or target"
                )
        target = np.asarray(expected, dtype=float)
        if target.shape != engine.caps.shape or not np.all(np.isfinite(target)):
            raise ValueError("Invalid live RRT sample")
        parent, point, scale = engine.extend(tree, target)
        reached = scale <= 1.0
        self.pending = tree, parent, point, reached, phase
        template = nodes[0]
        if isinstance(template, np.ndarray):
            proposed = point.astype(template.dtype)
        else:
            proposed = type(template)(map(float, point))
        return (
            (parent, proposed, reached)
            if engine.spec.trees == 2
            else (parent, proposed)
        )


def run_rrt_call(
    program, policy, method, args, session, location, output: RrtOutput
) -> tuple:
    """Execute the new tree through the ordinary predicates, readout and controller."""
    _, site, ordinal = location
    trial = RrtTrial(output)
    routes: list[tuple] = []

    def finish(run, values) -> None:
        if (run.site, run.ordinal) == (site, ordinal):
            trial.sync(values)
            trial.finished = True

    def install(value):
        if trial.finished:
            latest = next(r for r in reversed(session.runs) if r.site == site)
            points = plan_points(value, (len(trial.engine.weights),))
            if routes:
                if points is None or (points and routes[0][-len(points) :] != points):
                    raise ValueError(
                        "The regenerated route was overwritten in the planning call"
                    )
            elif (
                latest.ordinal == ordinal and points and _readout(points, trial.engine)
            ):
                route = tuple(output.chart.point(*p) for p in points)
                routes.append(route)
                value = replace_waypoints(value, route)
        return value

    session.on_loop_exit = finish

    def propose(values, *args):
        run = next(r for r in reversed(session.active) if r.site == site)
        return trial.propose(values, run.visits, *args)

    session.proposal_override = (site, ordinal, propose)
    try:
        with intercept_plan_write(policy, output.attribute, install):
            action = program.call(policy, method, args, session)
    finally:
        session.on_loop_exit = session.proposal_override = None
    latest = next((r for r in reversed(session.runs) if r.site == site), None)
    engine = trial.engine
    if trial.finished and engine.spec.trees == 2 and engine.meeting is None:
        raise NoTreeConnection("The regenerated RRT-Connect trees did not meet")
    if (
        not trial.finished
        or not trial.engine.added
        or len(routes) != 1
        or latest is None
        or latest.ordinal != ordinal
    ):
        raise ValueError("No unique executable route from the regenerated RRT")
    proposals = engine.samples + trial.connect_attempts
    tree_record: dict = {
        "initial_nodes": sum(engine.initial),
        "proposals": proposals,
        "added": engine.added,
        "blocked": proposals - engine.added,
        "shortened": engine.shortened,
    }
    if engine.spec.trees == 2:
        assert engine.meeting is not None
        first, i, second, j = engine.meeting
        tree_record.update(
            start_tree=output.start_tree,
            initial_by_tree=engine.initial,
            added_by_tree=[
                size - initial
                for size, initial in zip(engine.sizes, engine.initial, strict=True)
            ],
            extend_proposals=engine.samples,
            connect_proposals=trial.connect_attempts,
            connect_added=engine.connect,
            meeting={
                "nodes": ((first, i), (second, j)),
                "point": configuration(engine.points[first][i], engine.spec.wrap),
            },
        )
    return (
        action,
        engine,
        {
            "controller_output": output.attribute,
            "replacement": routes[0],
            "rrt": tree_record,
        },
    )


def configuration(point, wrap=()) -> tuple:
    """Canonical float coordinates for comparing simulator and tree endpoints."""
    if len(point) not in DIMENSIONS or not all(math.isfinite(x) for x in point):
        raise ValueError("Invalid physical configuration")
    return tuple(
        round(float(_wrap(x) if i in wrap else x), 9) for i, x in enumerate(point)
    )


def admitted_edges(engine: RrtReplay, start_tree: int) -> Iterator[tuple]:
    """New bounded edges in execution direction, from the start side to the goal side."""
    for tree, count in enumerate(engine.initial):
        nodes, parents = engine.points[tree], engine.links[tree]
        for child in range(count, engine.sizes[tree]):
            parent = int(parents[child])
            start = configuration(nodes[parent], engine.spec.wrap)
            end = configuration(nodes[child], engine.spec.wrap)
            if tree != start_tree:
                start, end = end, start
            if (
                start != end
                and engine.steps_between(nodes[parent], nodes[child]) <= 1 + REACH
            ):
                yield tree, parent, child, start, end


def start_root(engine: RrtReplay, tree: int) -> tuple | None:
    """A physical start can bind to a tree with a unique entry root."""
    roots = np.flatnonzero(engine.links[tree][: engine.initial[tree]] == -1)
    return (
        configuration(engine.points[tree][roots[0]], engine.spec.wrap)
        if len(roots) == 1
        else None
    )


def rrt_model(
    engine: RrtReplay,
    chart: "AffineGrid | ConfigurationChart",
    *,
    executed: bool,
    start_tree: int = 0,
) -> ActionModel:
    """Each independently admitted nonzero extension can certify the steer action."""
    root = start_root(engine, start_tree)
    if root is None:
        raise ValueError("The physical start of this RRT is ambiguous")
    sources: dict = defaultdict(set)
    if executed:
        for _, _, _, start, end in admitted_edges(engine, start_tree):
            sources[end].add(start)

    def project(point) -> tuple:
        coordinates = chart.coordinates(point)
        if len(coordinates) != len(engine.weights):
            raise ValueError(
                "The RRT chart requires every physical configuration coordinate"
            )
        return configuration(coordinates, engine.spec.wrap)

    goal = None
    if engine.spec.trees == 2:
        other = 1 - start_tree
        goal = (
            GoalNodes(
                configuration(engine.points[other][i], engine.spec.wrap)
                for i in range(engine.initial[other])
                if engine.links[other][i] == -1
            )
            or None
        )
    return ActionModel(
        root,
        project,
        goal,
        ("steer",),
        lambda action, a, b: action == "steer" and a in sources.get(b, ()),
        predecessors=lambda _action, b: sources.get(b, ()),
    )


def witness_waypoints(
    engine: RrtReplay, chart: "AffineGrid | ConfigurationChart", start_tree: int = 0
) -> list:
    """A short route from the root to a nonzero edge added by this invocation."""
    links, points = engine.links[start_tree], engine.points[start_tree]
    children = (
        child
        for t, _, child, _, _ in admitted_edges(engine, start_tree)
        if t == start_tree
    )
    index = min(children, key=lambda i: engine.depths[start_tree][i], default=-1)
    waypoints = []
    while index >= 0 and links[index] >= 0:
        waypoints.append(
            (
                configuration(points[index], engine.spec.wrap),
                chart.point(*points[index]),
            )
        )
        index = int(links[index])
    return waypoints[::-1]


def witness_routes(engine: RrtReplay, chart, start_tree: int) -> Iterator[list]:
    """Try a shallow start edge, then a goal-side edge on the joined path."""
    first = witness_waypoints(engine, chart, start_tree)
    if first:
        yield first
    if engine.meeting is None:
        return
    path = tree_path(engine)
    assert path is not None
    if path[0][0] != start_tree:
        path.reverse()
    route: list = []
    for tree, index in path:
        point = engine.points[tree][index]
        node = configuration(point, engine.spec.wrap)
        if not route or route[-1][0] != node:
            route.append((node, chart.point(*point)))
        if tree != start_tree and index >= engine.initial[tree]:
            parent = int(engine.links[tree][index])
            target = engine.points[tree][parent]
            end = configuration(target, engine.spec.wrap)
            if end != node:
                route.append((end, chart.point(*target)))
                yield route
                return
