"""Execute a candidate's own search output through the ordinary policy controller."""

# The live containers must have the same exact built-in types as the Check 1 decoder.
# pylint: disable=unidiomatic-typecheck
import math
from abc import abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np

from .grid_engine import GridSearch
from .policy_causality import (
    NO_TAIL,
    TAIL_AFTER,
    TAIL_REPLACES,
    Binding,
    PlanRule,
    plan_bindings,
    read_plan,
    replace_waypoints,
)
from .policy_grid_coordinates import CENTER_TOLERANCE, AffineGrid
from .policy_grounding import EVALUATION_ERRORS, AmbiguousProjection, Trajectory
from .policy_rrt_grounding import RRT_RULES, RrtOutput, rrt_output, run_rrt_call
from .policy_runner import action_tuple, intercept_plan_write, plan_points, run_episode
from .policy_verify import GridExplanation, GridMapping, bind, point_functions
from .selectors import select


@dataclass(frozen=True)
class ControllerOutput:
    """A stored waypoint sequence, or the primitive returned by a decision call."""

    attribute: str | None
    value: tuple


@dataclass(frozen=True)
class ReturnedPathOutput:
    """One witnessed search return, its frozen conversion, and the receiving cache."""

    rule: PlanRule
    cells: tuple
    chart: AffineGrid
    tolerance = CENTER_TOLERANCE

    @property
    def attribute(self) -> str:
        """Controller cache receiving the return."""
        return self.rule.attribute

    def point(self, cell) -> tuple:
        """Use the same cell-to-waypoint conversion for replay and attribution."""
        return self.chart.point(*cell)

    @classmethod
    def match(
        cls, part, call, run, policy, cells, chart, readout, development
    ) -> "ReturnedPathOutput | None":
        """Bind exactly one storage location to the actual converted return objects."""
        if not cells:
            return None
        # Older banks bound the storage location for Check 2 alone.
        legacy = part.get("grounding", {}).get("returned_path_outputs", ())
        frozen = {PlanRule(**r) for r in part.get("plan_rules", ())}
        matches = []
        for attribute, points in call.plans_after.items():
            if not points:
                continue
            tail = TAIL_AFTER if len(points) == len(cells) + 1 else NO_TAIL
            rule = PlanRule(attribute, readout, tail)
            if not development and rule not in frozen and attribute not in legacy:
                continue
            output = cls(rule, cells, chart)
            if output.stored_route(run, getattr(policy, attribute, None)) == points:
                matches.append(output)
        return matches[0] if len(matches) == 1 else None

    def stored_route(self, run, value) -> tuple | None:
        """Verify object provenance, the frozen geometry, and any final target."""
        for path in run.capture.projected_paths:
            if path.cells != self.cells or not path.stored_in(value):
                continue
            if len(value) != len(self.cells) + self.rule.tail:
                continue
            if self.chart.disagreement(path.pairs()):
                continue
            points = plan_points(value, (2,))
            if points:
                try:
                    endpoint = self.chart.project(points[-1])
                except AmbiguousProjection:
                    continue
                if endpoint == self.cells[-1]:
                    return points
        return None

    def delivered_after_edit(self, engine, executed) -> bool:
        """Check the same return-to-cache link on the counterfactual search."""
        cells = engine.path()
        if not cells:
            return False
        edited = replace(self, cells=cells)
        value = getattr(executed["policy"], self.attribute, None)
        return edited.stored_route(executed["target"], value) is not None


class SelectableResult(Protocol):
    """A hashable reconstructed search result consumed by the policy's own selector."""

    @abstractmethod
    def install(self, values: dict) -> bool:
        """Install at loop exit. Return True for an identical ordered result."""

    @abstractmethod
    def endpoint(self, route: tuple) -> tuple | None:
        """Identify the abstract destination if this route comes from this result."""


@dataclass(frozen=True)
class PostSearchOutput:
    """A policy selects from this result and writes the route to this attribute."""

    attribute: str
    result: SelectableResult


def _grid_endpoint(
    root: tuple,
    parents: dict,
    route: tuple | None,
    chart: AffineGrid,
    *,
    allow_suffix: bool = False,
) -> tuple | None:
    """Read a chain with optional root and a final waypoint inside the selected cell."""
    if not route or any(
        len(point) != 2 or not all(math.isfinite(x) for x in point) for point in route
    ):
        return None
    endpoint = chart.project(route[-1])
    # A controller may store the selected cell centre and then append an exact
    # physical target in that cell. Both waypoints describe the same endpoint.
    if len(route) > 1 and math.dist(chart.point(*endpoint), route[-2]) <= 1e-7:
        route = route[:-1]
    cell: tuple | None = endpoint
    # Walk exactly as many links as the emitted route represents. The last
    # waypoint can be a continuous target rather than its cell's centre.
    for index in range(len(route) - 1, -1, -1):
        if cell is None or (cell != root and cell not in parents):
            return None
        if (
            index < len(route) - 1
            and math.dist(chart.point(*cell), route[index]) > 1e-7
        ):
            return None
        if index == 0:
            return (
                endpoint
                if allow_suffix or cell == root or parents.get(cell) == root
                else None
            )
        cell = parents.get(cell)
    return None


@dataclass(frozen=True)
class ReachabilityResult:
    """Ordered output dictionaries of an independently executed exhaustive grid."""

    mapping: GridMapping
    root: tuple
    parents: tuple
    costs: tuple
    chart: AffineGrid

    def install(self, values: dict) -> bool:
        """Replace both mapped tables while retaining aliases and numeric types."""
        parents = select(values, self.mapping.parents)
        costs = select(values, self.mapping.costs)
        if (
            select(values, self.mapping.root) != self.root
            or select(values, self.mapping.frontier)
            or type(parents) is not dict
            or type(costs) is not dict
            or parents is costs
        ):
            raise ValueError("Could not bind the exhausted search at its exit")
        unchanged = (
            tuple(parents.items()) == self.parents
            and tuple(costs.items()) == self.costs
        )
        # Mutate the actual dictionaries so closures and other aliases see the
        # replacement. Preserve the candidate's iteration order for tie-breaks.
        parents.clear()
        parents.update(self.parents)
        integer_keys = {cell for cell, value in costs.items() if type(value) is int}
        all_integers = len(integer_keys) == len(costs)
        costs.clear()
        for cell, value in self.costs:
            integral = (all_integers or cell in integer_keys) and float(
                value
            ).is_integer()
            costs[cell] = int(value) if integral else value
        return unchanged

    def endpoint(self, route: tuple) -> tuple | None:
        """Read the policy's chosen cell from a route through this tree."""
        return _grid_endpoint(self.root, dict(self.parents), route, self.chart)


def independent_grid(explanation, run) -> GridSearch:
    """Run the frozen rule from the entry checkpoint without reading later frames."""
    _, inputs = next(run.capture.frames())
    grid = bind(explanation, inputs, run.capture.callables, run)
    # A bounded trace cannot justify unbounded exploration under a different heap tie.
    for _ in range(run.visits + 1):
        if grid.phase == "done":
            return grid
        grid.step()
    if grid.phase != "done":
        raise ValueError("Independent grid replay exceeded the recorded pass budget")
    return grid


def _post_search_output(
    grounding, cached, observed, explanation, run, chart, development
) -> PostSearchOutput | None:
    if development:
        names = grounding.setdefault("post_search_outputs", [])
        for name, route in cached.items():
            if (
                name not in names
                and _grid_endpoint(observed.root, observed.parents, route, chart)
                is not None
            ):
                names.append(name)
    # At the end of get_action the controller may already have consumed some
    # waypoints. This only locates the cache. The replay must exhibit a full route.
    matches = [
        name
        for name in grounding.get("post_search_outputs", ())
        if _grid_endpoint(
            observed.root,
            observed.parents,
            cached.get(name),
            chart,
            allow_suffix=True,
        )
        is not None
    ]
    if len(matches) != 1:
        return None
    grid = independent_grid(explanation, run)
    if grid.frontier or grid.phase != "done":
        return None
    result = ReachabilityResult(
        explanation.mapping,
        grid.root,
        tuple(grid.observed_parents().items()),
        tuple(grid.costs.items()),
        chart,
    )
    return PostSearchOutput(matches[0], result)


def _output_rules(cached, tree, functions, names, inputs) -> Iterator[dict]:
    """Learn full-path readouts, including the source of a controller's final target."""
    for name, points in cached.items():
        for rule, binding in plan_bindings(
            name, points, tree, functions, names
        ).items():
            if rule.kept != "all" or not isinstance(binding, Binding):
                continue
            if binding.endpoint != tree.goal:
                continue
            tails = [None]
            if binding.tail:
                tails = [
                    key
                    for key, value in inputs.items()
                    if type(value) in (tuple, list)
                    and len(value) == len(binding.tail[0])
                    and all(isinstance(v, (float, int, np.number)) for v in value)
                    and tuple(value) == binding.tail[0]
                ]
            for tail_input in tails:
                yield {
                    "attribute": name,
                    "function": rule.function,
                    "skip": binding.skip,
                    "tail_input": tail_input,
                    "replace_last": rule.tail == TAIL_REPLACES,
                }


def controller_output(
    domain,
    part,
    call,
    run,
    before_state,
    after,
    pair,
    development,
    chart,
    *,
    returned_paths=None,
) -> ControllerOutput | ReturnedPathOutput | PostSearchOutput | RrtOutput | None:
    """Find an executable output of this candidate at this particular planning call."""
    grounding = part["grounding"]
    rule = grounding["rule"]
    explanation, observed = pair
    if rule["kind"] == "domain":
        supplied = getattr(domain, "grounding_output", None)
        return supplied(rule, explanation, run, before_state) if supplied else None
    if rule["kind"] in RRT_RULES:
        return rrt_output(grounding, call, pair, chart, development, after)
    if not isinstance(explanation, GridExplanation):
        return None
    cached = {name: points for name, points in call.plans_after.items() if points}
    if not cached:
        return None
    if explanation.spec.goal_timing == "none":
        return _post_search_output(
            grounding, cached, observed, explanation, run, chart, development
        )
    if not observed.reached_goal:
        return None
    if "returned_path_readout" in rule:
        if returned_paths is not None and explanation.identifier not in returned_paths:
            return None
        cells = independent_grid(explanation, run).path()
        if returned_paths is None:
            output = ReturnedPathOutput.match(
                part,
                call,
                run,
                after,
                cells,
                chart,
                rule["returned_path_readout"],
                development,
            )
            if development and output is not None:
                output.rule.freeze(part)
            return output
        output = returned_paths[explanation.identifier]
        # The physical rollout receives the independently regenerated cells.
        return replace(output, cells=cells) if cells == output.cells else None
    functions = point_functions(run.capture.callables, after)
    _, inputs = next(run.capture.frames())
    if development:
        rules = grounding.setdefault("outputs", [])
        for proposal in _output_rules(
            cached, observed, functions, part["readouts"], inputs
        ):
            if proposal not in rules:
                rules.append(proposal)
    outputs = set()
    grid = None
    for template in grounding.get("outputs", []):
        name = template["attribute"]
        point = functions.get(template["function"])
        if name not in cached or point is None:
            continue
        key = template["tail_input"]
        if key is not None and key not in inputs:
            continue
        try:
            tail = (tuple(inputs[key]),) if key is not None else ()
            binding = Binding(
                template["skip"], observed.goal, tail, template["replace_last"]
            )
            if read_plan(observed, point, binding) != cached[name]:
                continue
        except EVALUATION_ERRORS:
            continue
        if grid is None:
            grid = independent_grid(explanation, run)
        if grid.reached_goal:
            # The observed readout identifies the storage location. The candidate's
            # physical chart determines where its regenerated waypoints actually go.
            points = read_plan(grid, lambda cell: chart.point(*cell), binding)
            outputs.add(ControllerOutput(name, points))
    return outputs.pop() if len(outputs) == 1 else None


def _same_input(actual, expected) -> bool:
    if hasattr(actual, "type_features") and hasattr(actual, "data"):
        if not hasattr(expected, "data") or actual.type_features != getattr(
            expected, "type_features", None
        ):
            return False
        actual, expected = actual.data, expected.data
    try:
        np.testing.assert_equal(actual, expected)
    except AssertionError:
        return False
    return True


def _run_returned_path(
    program, policy, method, args, session, location, output, observed
) -> tuple[Any, dict]:
    """Replace one concrete grid return and verify a single write by its real caller."""
    installed = []
    routes = []

    def substitute(run, value):
        if (run.site, run.ordinal) != location:
            return value
        if type(value) not in (list, tuple) or tuple(value) != output.cells:
            raise ValueError("The search return did not reproduce the candidate path")
        installed.append(run)
        return type(value)((i, j) for i, j in output.cells)

    def receive(value):
        if installed:
            route = output.stored_route(installed[-1], value)
            if route is not None:
                routes.append(route)
        return value

    session.on_loop_result = substitute
    try:
        with intercept_plan_write(policy, output.attribute, receive):
            action = program.call(policy, method, args, session)
    finally:
        session.on_loop_result = None
    if len(installed) != 1 or routes != [observed]:
        raise ValueError(
            "The caller did not deliver the regenerated path to the controller once"
        )
    return action, {
        "controller_output": output.attribute,
        "returned_path_readout": output.rule.function,
        "replacement": routes[0],
    }


def _run_selector(
    program, policy, method, args, session, site, ordinal, output, observed
) -> tuple[Any, dict]:
    """Give the candidate result to the unmodified code between search and control."""
    installations = []
    previous = None
    previous_points = None
    depth = 0
    choices: dict[tuple, tuple[tuple, tuple]] = {}

    def read_route() -> None:
        # Inspect the producer and its enclosing callers as each returns. A
        # controller may pop waypoints later in this very same decision call.
        nonlocal depth
        if len(session.stack) != depth:
            return
        depth -= 1
        value = getattr(policy, output.attribute, None)
        points = plan_points(value)
        if not points or (value is previous and points == previous_points):
            return
        selected = output.result.endpoint(points)
        if selected is not None:
            choices.setdefault(points[-1], (points, selected))

    def install(run, values) -> None:
        nonlocal previous, previous_points, depth
        if (run.site, run.ordinal) != (site, ordinal):
            return
        previous = getattr(policy, output.attribute, None)
        previous_points = plan_points(previous)
        installations.append(output.result.install(values))
        depth = len(session.stack)
        session.on_method_exit = read_route

    session.on_loop_exit = install
    try:
        action = program.call(policy, method, args, session)
    finally:
        session.on_loop_exit = None
        session.on_method_exit = None
    latest = next((r for r in reversed(session.runs) if r.site == site), None)
    if len(installations) != 1 or latest is None or latest.ordinal != ordinal:
        raise ValueError(
            "No route can be attributed uniquely to this search invocation"
        )
    if not choices:
        raise ValueError(
            "The policy did not produce a route readable from the regenerated result"
        )
    if len(choices) != 1:
        raise ValueError("The call produced two possible selected routes")
    route, endpoint = next(iter(choices.values()))
    same_choice = route[-1] == observed[-1]
    if installations[0] and not same_choice:
        raise ValueError(
            "Identical search results did not reproduce the selected waypoint"
        )
    return action, {
        "controller_output": output.attribute,
        "replacement": route,
        "selection": {
            "ordinary_waypoint": observed[-1],
            "candidate_waypoint": route[-1],
            "candidate_endpoint": endpoint,
            "same_waypoint": same_choice,
            "same_ordered_search_result": installations[0],
        },
    }


def paired_rollout(
    program,
    domain,
    case,
    location,
    output,
    observed,
    input_state,
    controls,
    measure,
    *,
    on_rrt_replay=None,
) -> dict:
    """Fresh reset, identical prefix, one substitution, then live closed-loop control."""
    index, site, ordinal = location
    substitutions = 0
    delivery: dict = {}
    regenerated = None
    if isinstance(output, RrtOutput):
        program = output.variant(program)

    def substitute(policy, method, args, session) -> object:
        nonlocal substitutions, regenerated
        if not _same_input(args[0], input_state):
            raise ValueError("The concrete planning input was not reproduced")

        if isinstance(output, RrtOutput):
            action, regenerated, evidence = run_rrt_call(
                program, policy, method, args, session, location, output
            )
            delivery.update(evidence)
            substitutions += 1
            return action

        if isinstance(output, ReturnedPathOutput):
            action, evidence = _run_returned_path(
                program,
                policy,
                method,
                args,
                session,
                (site, ordinal),
                output,
                observed,
            )
            delivery.update(evidence)
            substitutions += 1
            return action

        if isinstance(output, PostSearchOutput):
            action, evidence = _run_selector(
                program, policy, method, args, session, site, ordinal, output, observed
            )
            delivery.update(evidence)
            substitutions += 1
            return action

        delivery.update(
            controller_output=output.attribute or "returned primitive",
            replacement=output.value,
        )

        def reached_site() -> bool:
            last = next((r for r in reversed(session.runs) if r.site == site), None)
            return last is not None and last.ordinal == ordinal and last.exited

        if output.attribute is None:
            original = program.call(policy, method, args, session)
            if (
                method != "get_action"
                or not reached_site()
                or action_tuple(original) != observed
            ):
                raise ValueError("The declared primitive return was not reproduced")
            substitutions += 1
            if isinstance(original, np.ndarray):
                return np.asarray(output.value, dtype=original.dtype)
            return type(original)(output.value)

        def install(value):
            nonlocal substitutions
            if reached_site() and plan_points(value) == observed:
                value = replace_waypoints(value, output.value)
                substitutions += 1
            return value

        with intercept_plan_write(policy, output.attribute, install):
            return program.call(policy, method, args, session)

    terminal = None
    rrt_states: list = []
    rrt_controls: list = []

    def remember(state, action) -> None:
        nonlocal terminal
        terminal = state
        if isinstance(output, RrtOutput) and on_rrt_replay is not None:
            rrt_states.append(measure(state))
            if action is not None:
                rrt_controls.append(action)

    replay = run_episode(
        program,
        domain,
        case,
        capture=False,
        after_state=remember,
        override_call=(index, substitute),
    )
    prefix_length = max(0, index - 1)
    if [c.action for c in replay.calls[1:index]] != controls[:prefix_length]:
        raise ValueError("The actions before the planning call did not reproduce")
    if substitutions != 1:
        raise ValueError(
            f"Expected one substitution at the planning call, observed {substitutions}"
        )
    final = measure(terminal)
    if regenerated is not None and on_rrt_replay is not None:
        on_rrt_replay((regenerated, Trajectory(rrt_states, rrt_controls)))
    return {
        "candidate": {
            "solved": final.goal,
            "steps": replay.steps,
            "observation": final.observation,
        },
        **delivery,
        "episode_seed": case[1],
        "prefix_steps": prefix_length,
        "substitutions": substitutions,
    }
