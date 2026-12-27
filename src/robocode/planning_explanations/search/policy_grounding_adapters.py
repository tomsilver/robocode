"""Bind search explanations to Check 2 and gather evidence from real domain steps."""

import copy
import math
from collections.abc import Hashable, Iterator
from dataclasses import dataclass

import numpy as np

from .grid_engine import GridSearch
from .policy_domains import physical_observation
from .policy_grid_coordinates import AffineGrid, boundary_rules, grid_coordinate_rule
from .policy_grid_coordinates import returned_path_rule as returned_path_rule
from .policy_grounding import (
    EVALUATION_ERRORS,
    ActionModel,
    AmbiguousProjection,
    GoalNodes,
    PhysicalState,
    PointGoalInput,
    Trajectory,
    check_environment,
)
from .policy_rrt import RrtExplanation, RrtReplay
from .policy_rrt_grounding import (
    RRT_RULES,
    ConfigurationChart,
    admitted_edges,
    configuration,
    rrt_model,
    start_root,
    witness_routes,
)
from .policy_runner import action_tuple
from .policy_verify import GridExplanation

PROTOCOL = "weak-action-witness-v2"
GRID_PROBE_STARTS = 3


def grounding_domain(domain) -> dict:
    """Freeze which form of the task goal the simulator supplies."""
    has_target = callable(getattr(domain, "task_target_point", None))
    return {
        **domain.describe(),
        "check2_goal": "target_point" if has_target else "predicate",
    }


def _check_model_projection(chart, observed, name, sites) -> dict | None:
    """Compare this invocation's observations against the frozen map, without fitting."""
    if observed is None:
        return {"status": "unresolved", "reason": "missing_model_readout"}
    samples = [observed[name, site] for site in sites if (name, site) in observed]
    if not samples:
        # A run can stop before it queries its model. A different conversion
        # actually observed in that predicate needs its own binding.
        if any(selector == name and pairs for (selector, _), pairs in observed.items()):
            return {"status": "unresolved", "reason": "missing_model_readout"}
        return None
    if any(sample is None for sample in samples):
        return {"status": "rejected", "reason": "model_projection_mismatch"}
    try:
        mismatch = chart.disagreement(
            pair for sample in samples for pair in sample.items()
        )
    except EVALUATION_ERRORS:
        return {"status": "unresolved", "reason": "invalid_model_readout"}
    if mismatch:
        return {"status": "rejected", "reason": "model_projection_mismatch", **mismatch}
    return None


def _physical_chart(rule: dict) -> AffineGrid | ConfigurationChart:
    if rule["kind"] == "configuration-rrt":
        return ConfigurationChart(rule["dimensions"])
    return AffineGrid.from_rule(rule)


def validate_rule(rule: dict) -> None:
    """Validate a portable interpretation; a domain may supply a named model."""
    kind = rule.get("kind")
    if kind == "affine-grid" or kind in RRT_RULES:
        _physical_chart(rule)
        if "model_readouts" in rule:
            bindings = rule["model_readouts"]
            if (
                kind != "affine-grid"
                or not isinstance(bindings, dict)
                or not bindings
                or not all(
                    isinstance(name, str)
                    and name
                    and isinstance(sites, list)
                    and sites
                    and all(isinstance(s, str) and s for s in sites)
                    for name, sites in bindings.items()
                )
            ):
                raise ValueError(
                    "A model readout needs a predicate selector and a conversion site"
                )
        if "returned_path_readout" in rule and (
            kind != "affine-grid"
            or not isinstance(rule["returned_path_readout"], str)
            or not rule["returned_path_readout"]
        ):
            raise ValueError("A returned grid path needs a named conversion site")
        if "returned_path_attributes" in rule:
            names = rule["returned_path_attributes"]
            if (
                "returned_path_readout" not in rule
                or not isinstance(names, list)
                or not names
                or not all(isinstance(n, str) and n for n in names)
            ):
                raise ValueError("A returned grid path needs named waypoint attributes")
        if "start_tree" in rule and (
            kind not in RRT_RULES
            or not isinstance(rule["start_tree"], int)
            or isinstance(rule["start_tree"], bool)
            or rule["start_tree"] not in (0, 1)
        ):
            raise ValueError("The start tree must be a zero-based RRT tree index")
    elif kind == "domain":
        if not isinstance(rule.get("name"), str) or not rule["name"]:
            raise ValueError("A domain grounding needs a named model")
    elif kind == "unavailable":
        if not rule.get("reason"):
            raise ValueError("An unavailable grounding needs a reason")
    else:
        raise ValueError(f"Unknown Check 2 rule {kind!r}")


def site_groundings(
    program,
    domain,
    parts: dict,
    runs: dict,
    declared: dict | None,
    returned_projections: dict,
    inputs: dict,
) -> dict:
    """Propose interpretations on development. An empty declaration disables Check 2."""
    if declared == {}:
        return {}
    rules = dict(declared or {})
    if set(rules) - program.sites.keys():
        raise ValueError("Grounding declaration names an unknown loop site")
    for rule in rules.values():
        validate_rule(rule)
    for site, part in parts.items():
        if part["status"] != "search":
            continue
        rule = rules.get(site)
        propose = getattr(domain, "propose_grounding", None)
        if rule is None and propose is not None:
            rule = propose(part["explanations"], runs[site])
        if rule is None:
            explanations = part["explanations"]
            if isinstance(explanations[0], GridExplanation):
                rule = grid_coordinate_rule(
                    explanations, runs[site], returned_projections[site]
                )
            elif any(_planar_rrt(e) for e in explanations):
                rule = {
                    "kind": "planar-rrt",
                    "origin": (0.0, 0.0),
                    "axes": ((1.0, 0.0), (0.0, 1.0)),
                }
            else:
                rule = {"kind": "unavailable", "reason": "missing_action_model"}
        if rule["kind"] == "affine-grid" and "boundary" not in rule:
            grids = [e for e in part["explanations"] if isinstance(e, GridExplanation)]
            edges = (
                boundary_rules(AffineGrid.from_rule(rule), grids, inputs.get(site, ()))
                if grids
                else {"boundary": ("unknown", "unknown")}
            )
            rule = {**rule, **edges}
        validate_rule(rule)
        rules[site] = rule
    return rules


def _planar_rrt(explanation) -> bool:
    return (
        isinstance(explanation, RrtExplanation)
        and explanation.spec.trees in (1, 2)
        and len(explanation.spec.weights) == 2
        and not explanation.spec.wrap
    )


def _start_side(
    rule, engine, chart, observation, bindings, identifier, development
) -> int | None:
    """Bind the physical start on development and reuse that role on every later call."""
    if engine.spec.trees == 1:
        if rule.get("start_tree", 0) != 0:
            raise ValueError("A single RRT has only tree zero")
        return 0
    side = rule.get("start_tree", (bindings or {}).get(identifier))
    if side is None and development:
        point = configuration(chart.coordinates(observation), engine.spec.wrap)
        matches = [t for t in (0, 1) if start_root(engine, t) == point]
        if len(matches) == 1:
            side = matches[0]
    if side is not None and development and bindings is not None:
        bindings[identifier] = side
    return side


def _grid_model(engine: GridSearch, rule: dict) -> ActionModel:
    chart = AffineGrid.from_rule(rule)

    def permits(action, source, target) -> bool:
        di, dj = action
        return (
            (source[0] + di, source[1] + dj) == target
            and (engine.free is None or source == engine.root or engine.free(source))
            and engine.allows_move(source, di, dj)
        )

    def target(action, source) -> tuple:
        dest = (source[0] + action[0], source[1] + action[1])
        return dest, chart.point(*dest)

    return ActionModel(
        engine.root,
        chart.project,
        GoalNodes([engine.goal]) if engine.spec.goal_timing != "none" else None,
        engine.spec.offsets,
        permits,
        predecessors=lambda action, dest: [(dest[0] - action[0], dest[1] - action[1])],
        witness_target=target,
    )


@dataclass
class WitnessRequest:
    """A surviving interpretation and its individual simulator obligations."""

    model: ActionModel
    entry: PhysicalState
    record: dict
    tree: RrtReplay | None = None
    chart: AffineGrid | ConfigurationChart | None = None
    start_tree: int = 0
    call_index: int = 0


class EpisodeGrounding:
    """Collect actual states once per episode, independently of candidate selection."""

    def __init__(self, domain) -> None:
        self.domain = domain
        self.states: list[PhysicalState] = []
        self.controls: list = []
        self.paths: list[Trajectory] = []
        self.error = ""
        self.entry: PhysicalState | None = None
        self.input_error = ""
        self.probe_errors: list[str] = []
        self.eligible: dict[str, set[str]] = {}
        self.pending_witnesses: list[WitnessRequest] = []

    def measure(self, state) -> PhysicalState:
        """Both readouts refer to the current simulator state, before the next step."""
        observation = copy.deepcopy(physical_observation(self.domain, state))
        try:
            return PhysicalState(observation, self.domain.task_goal(state))
        except EVALUATION_ERRORS:
            return PhysicalState(observation, None)

    def capture_input(self, state) -> None:
        """Capture the root and any explicit task point before the policy runs."""
        try:
            entry = self.measure(state)
            read_target = getattr(self.domain, "task_target_point", None)
            if callable(read_target):
                try:
                    point = tuple(read_target(state))
                    if not point or not all(
                        isinstance(x, int) or math.isfinite(x) for x in point
                    ):
                        raise ValueError("A task target needs finite coordinates")
                    target = tuple(
                        int(x) if isinstance(x, (int, np.integer)) else float(x)
                        for x in point
                    )
                except EVALUATION_ERRORS:
                    target = None
                entry = PointGoalInput(entry.observation, entry.goal, target)
            self.entry = entry
            self.input_error = ""
        except EVALUATION_ERRORS as exc:
            self.entry = None
            self.input_error = str(exc)

    def observe(self, state, action) -> None:
        """Callback on the ordinary rollout, including reset and the terminal state."""
        if self.error:
            return
        try:
            self.states.append(self.measure(state))
        except EVALUATION_ERRORS as exc:
            self.error = str(exc)
            return
        if action is not None:
            self.controls.append(action)

    def _probe_reset(self, case: tuple, token: object) -> object:
        if token is None:
            return self.domain.reset(case)[0]
        return self.domain.reset_witness(case, token)[0]

    def collect(self, case: tuple, parts: dict) -> None:
        """Execute optional domain proposals; every accepted edge is a simulator step.

        Proposers receive the case and the candidate interpretations by site.
        A proposal is (start, controls). None starts from the episode reset. A
        domain supporting other starts validates and restores them in reset_witness.
        Every intermediate state can also serve as the start of a witness.
        """
        if self.error:
            return
        self.paths.append(Trajectory(self.states, self.controls, "ordinary episode"))
        proposals = getattr(self.domain, "witness_proposals", None)
        if proposals is None:
            return
        interpretations = {
            site: (
                copy.deepcopy(part["grounding"]["rule"]),
                tuple(part["explanations"]),
            )
            for site, part in parts.items()
            if "grounding" in part and part["status"] == "search"
        }
        try:
            for index, (start, controls) in enumerate(proposals(case, interpretations)):
                try:
                    state = self._probe_reset(case, start)
                    states = [self.measure(state)]
                except EVALUATION_ERRORS as exc:
                    self.probe_errors.append(f"probe {index}: {exc}")
                    continue
                applied = []
                try:
                    for action in controls:
                        state, terminated, truncated = self.domain.step(action)
                        states.append(self.measure(state))
                        applied.append(action)
                        if terminated or truncated:
                            break
                except EVALUATION_ERRORS as exc:
                    self.probe_errors.append(f"probe {index}: {exc}")
                self.paths.append(Trajectory(states, applied, f"probe {index}", start))
        except EVALUATION_ERRORS as exc:
            self.probe_errors.append(str(exc))

    def manifest(self) -> dict:
        """Episode-scoped provenance for certificates, including the control prefix."""
        return {
            "trajectories": [
                {
                    "source": p.source,
                    "start": p.states[0].observation,
                    "reset_token": p.reset_token,
                    "controls": p.controls,
                }
                for p in self.paths
            ],
            "observation_error": self.error or None,
            "probe_errors": self.probe_errors,
            "attributed_policy_work": 0,
        }

    def finish_witnesses(self, case, parts) -> None:
        """Share legal simulator trajectories across surviving interpretations."""
        if not self.eligible:
            return
        eligible = {
            site: {
                **parts[site],
                "explanations": [
                    e for e in parts[site]["explanations"] if e.identifier in ids
                ],
            }
            for site, ids in self.eligible.items()
        }
        self.collect(case, eligible)
        attempted: set = set()
        checked = []
        for request in self.pending_witnesses:
            try:
                model, entry = request.model, request.entry
                evidence = check_environment(model, entry, self.paths)
                if evidence.get("missing_actions") and callable(
                    getattr(self.domain, "witness_control_to", None)
                ):
                    if model.witness_target:
                        evidence = self._missing_witnesses(
                            model, entry, case, evidence, attempted
                        )
                    elif request.tree is not None:
                        evidence = self._steer_witness(
                            request, case, evidence, attempted
                        )
                checked.append((request, evidence, len(self.paths)))
            except EVALUATION_ERRORS as exc:
                request.record.update(
                    status="unresolved", reason="grounding_evaluation", error=str(exc)
                )
        for request, evidence, count in checked:
            # Even a later probe for a different action can expose a goal mismatch.
            if count != len(self.paths):
                evidence = check_environment(request.model, request.entry, self.paths)
            if request.tree is not None and evidence["witnesses"]:
                witness = evidence["witnesses"][0]
                side, parent, child = next(
                    (t, p, c)
                    for t, p, c, a, b in admitted_edges(
                        request.tree, request.start_tree
                    )
                    if witness["abstract_endpoints"] == [a, b]
                )
                witness["candidate_edge"] = {
                    "parent_index": parent,
                    "child_index": child,
                }
                if request.tree.spec.trees == 2:
                    witness["candidate_edge"].update(
                        tree=side,
                        direction=(
                            "parent_to_child"
                            if side == request.start_tree
                            else "child_to_parent"
                        ),
                    )
            request.record.pop("reason", None)
            request.record.update(evidence)
        self.pending_witnesses.clear()

    def _steer_witness(
        self, request: WitnessRequest, case, evidence, attempted
    ) -> dict:
        """Approach an admitted RRT edge in its physical direction."""
        tree = request.tree
        assert tree is not None and request.chart is not None
        for points in witness_routes(tree, request.chart, request.start_tree):
            key = (
                request.chart,
                request.call_index,
                request.model.root,
                tuple(points),
                tree.spec.wrap,
            )
            if key in attempted:
                continue
            attempted.add(key)
            try:
                # Call zero is reset. Action call n+1 starts after n controls.
                probe = self._approach_edge(
                    request.model, points, case, max(0, request.call_index - 1)
                )
            except EVALUATION_ERRORS as exc:
                self.probe_errors.append(f"RRT edge probe: {exc}")
                continue
            self.paths.append(probe)
            evidence = check_environment(request.model, request.entry, self.paths)
            if not evidence["missing_actions"]:
                break
        return evidence

    def _probe_starts(
        self, model: ActionModel, horizon: int
    ) -> Iterator[tuple[int, int, Hashable]]:
        """One replayable prefix per reached cell, including newly appended trials."""
        seen: set[Hashable] = set()
        for path_index, path in enumerate(self.paths):
            for prefix, physical in enumerate(path.states):
                if prefix >= horizon:
                    break
                if physical.goal:
                    continue
                try:
                    node = model.project(physical.observation)
                except EVALUATION_ERRORS:
                    continue
                if node is not None and node not in seen:
                    seen.add(node)
                    yield path_index, prefix, node

    def _missing_witnesses(self, model, entry, case, evidence, attempted) -> dict:
        """Try each missing move from a bounded number of distinct reached cells."""
        # Equivalent grid projections stop a trial in the same target cell.
        chart = getattr(model.project, "__self__", None)
        projection = chart if isinstance(chart, AffineGrid) else id(model.project)
        remaining = dict.fromkeys(model.actions, GRID_PROBE_STARTS)
        for path_index, prefix, source in self._probe_starts(
            model, self.domain.max_steps(case)
        ):
            for action in model.actions:
                if not remaining[action] or action not in evidence["missing_actions"]:
                    continue
                try:
                    proposal = model.witness_target(action, source)
                    if proposal is None or not model.permits(
                        action, source, proposal[0]
                    ):
                        continue
                    dest, physical_target = proposal
                    target = (dest, tuple(physical_target))
                except EVALUATION_ERRORS as exc:
                    self.probe_errors.append(f"action proposal: {exc}")
                    continue
                remaining[action] -= 1
                key = (projection, path_index, prefix, source, target)
                if key in attempted:
                    continue
                attempted.add(key)
                try:
                    probe = self._approach_edge(
                        model,
                        [target],
                        case,
                        prefix,
                        path=self.paths[path_index],
                        source=source,
                        label="action probe",
                    )
                    self.paths.append(probe)
                    evidence = check_environment(model, entry, self.paths)
                except EVALUATION_ERRORS as exc:
                    self.probe_errors.append(f"action probe: {exc}")
            if not any(remaining[a] for a in evidence["missing_actions"]):
                break
        return evidence

    def _approach_edge(
        self,
        model,
        points,
        case,
        prefix_length,
        *,
        path: Trajectory | None = None,
        source=None,
        label="RRT edge probe",
    ) -> Trajectory:
        """Replay the source prefix from its own reset, then steer in the simulator."""
        token = None if path is None else path.reset_token
        controls = self.controls if path is None else path.controls
        state = self._probe_reset(case, token)
        probe = Trajectory(
            [self.measure(state)], [], f"{label} {len(self.paths)}", token
        )

        def step(action) -> bool:
            nonlocal state
            state, terminated, truncated = self.domain.step(action)
            probe.states.append(self.measure(state))
            probe.controls.append(action_tuple(action))
            return terminated or truncated

        for action in controls[:prefix_length]:
            if step(action):
                return probe
        node = model.project(probe.states[-1].observation)
        if node != (model.root if source is None else source):
            return probe
        for point, target in points:
            while node != point:
                if len(probe.controls) >= self.domain.max_steps(case):
                    return probe
                if step(self.domain.witness_control_to(state, target)):
                    return probe
                try:
                    reached = model.project(probe.states[-1].observation)
                except AmbiguousProjection:
                    reached = None  # An intermediate step can cross an unowned edge.
                # A continuous move can advance within a single abstract grid cell.
                if node == reached and (
                    model.witness_target is None
                    or np.array_equal(
                        probe.states[-1].observation, probe.states[-2].observation
                    )
                ):
                    return probe
                node = reached
        return probe

    def check(
        self,
        rule: dict,
        candidates: dict,
        *,
        start_trees=None,
        development=False,
        defer_witnesses=False,
        site=None,
        call_index=0,
        model_points=None,
    ) -> dict:
        """Compare every Check 1 survivor with the same physical evidence."""
        results = {}
        bindings = rule.get("model_readouts", {})
        errors = {
            name: _check_model_projection(
                AffineGrid.from_rule(rule), model_points, name, sites
            )
            for name, sites in bindings.items()
        }
        for identifier, (explanation, engine) in candidates.items():
            failure = {"status": "unresolved", "attributed_policy_work": 0}
            try:
                predicate = (
                    explanation.mapping.model
                    if isinstance(explanation, GridExplanation)
                    and explanation.spec.model == "own"
                    else None
                )
                model_error = errors.get(predicate) if predicate is not None else None
                if (
                    bindings
                    and predicate not in bindings
                    and "returned_path_readout" not in rule
                ):
                    result = {**failure, "reason": "unbound_model_readout"}
                elif model_error:
                    result = {**failure, **model_error}
                elif rule["kind"] == "unavailable":
                    result = {**failure, "reason": rule["reason"]}
                elif self.error or self.entry is None:
                    result = {
                        **failure,
                        "reason": "missing_environment_observation",
                        "error": self.error or self.input_error,
                    }
                else:
                    tree, chart = None, None
                    side = 0
                    paths = [] if defer_witnesses else self.paths
                    if rule["kind"] == "domain":
                        model = self.domain.grounding_model(rule, explanation, engine)
                    elif (
                        rule["kind"] == "planar-rrt" and _planar_rrt(explanation)
                    ) or (
                        rule["kind"] == "configuration-rrt"
                        and isinstance(explanation, RrtExplanation)
                        and len(engine.weights) == rule["dimensions"]
                    ):
                        chart = _physical_chart(rule)
                        bound_side = _start_side(
                            rule,
                            engine,
                            chart,
                            self.entry.observation,
                            start_trees,
                            identifier,
                            development,
                        )
                        if bound_side is None:
                            results[identifier] = {
                                **failure,
                                "reason": "rrt_start_tree_unavailable",
                            }
                            continue
                        side = bound_side
                        tree = engine
                        model = rrt_model(engine, chart, executed=True, start_tree=side)
                    else:
                        model = (
                            _grid_model(engine, rule)
                            if rule["kind"] == "affine-grid"
                            and isinstance(engine, GridSearch)
                            else None
                        )
                    result = (
                        check_environment(model, self.entry, paths)
                        if model is not None
                        else {**failure, "reason": "missing_action_model"}
                    )
                    if (
                        defer_witnesses
                        and model is not None
                        and result.get("reason")
                        not in (
                            "root_mismatch",
                            "missing_input_projection",
                        )
                    ):
                        if site is not None:
                            self.eligible.setdefault(site, set()).add(identifier)
                        self.pending_witnesses.append(
                            WitnessRequest(
                                model, self.entry, result, tree, chart, side, call_index
                            )
                        )
                    if rule["kind"] == "affine-grid" and isinstance(engine, GridSearch):
                        result["abstract_goal_cell"] = engine.goal
            except EVALUATION_ERRORS as exc:
                result = {
                    **failure,
                    "reason": "grounding_evaluation",
                    "error": str(exc),
                }
            results[identifier] = result
        return results
