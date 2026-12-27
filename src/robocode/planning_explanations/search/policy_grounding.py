"""Check 2 of a causal search explanation, using executed environment trajectories."""

import json
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

EVALUATION_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    RuntimeError,
    AttributeError,
    ArithmeticError,
    AssertionError,
    OSError,
)


class AmbiguousProjection(ValueError):
    """The observation is on an edge whose owner could not be established."""

    def __init__(self, nodes: tuple[Hashable, ...]) -> None:
        self.nodes = nodes
        super().__init__("The grid boundary has no established owner")


def _goal_label(value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("The native task goal must supply a boolean label")
    return bool(value)


@dataclass(frozen=True)
class PhysicalState:
    """A concrete observation (or its declared readout) and the native task label."""

    observation: Any
    goal: bool | None

    def __post_init__(self) -> None:
        if self.goal is not None:
            object.__setattr__(self, "goal", _goal_label(self.goal))


@dataclass(frozen=True)
class PointGoalInput(PhysicalState):
    """Planning input of a point-target task. None marks an unreadable target."""

    target_point: tuple | None


class GoalNodes(frozenset[Hashable]):
    """Destinations used by the search. Exact membership is the default goal test."""

    def __call__(self, node: Hashable) -> bool:
        return node in self


@dataclass
class Trajectory:
    """One uninterrupted rollout from a valid state, with the controls actually used."""

    states: list[PhysicalState]
    controls: list
    source: str = ""
    reset_token: Any = None

    def __post_init__(self) -> None:
        if len(self.states) != len(self.controls) + 1:
            raise ValueError("A trajectory needs one more state than controls")


@dataclass(frozen=True)
class ActionModel:
    """The environment interpretation claimed by one Check 1 candidate.

    Project reads a concrete observation. Nodes are hashable and action IDs are
    distinct, hashable JSON-serializable labels. Permits tests the candidate's abstract
    transition relation. An optional exact predecessor index speeds up the same
    endpoint test for models such as a grid. A GoalNodes goal exposes the exact
    destinations for point-target comparison. Predicate tasks can use any goal callable.
    """

    root: Hashable
    project: Callable
    abstract_goal: Callable | None
    actions: Sequence
    permits: Callable
    predecessors: Callable | None = None
    # Optional proposal from an observed source: (abstract target, physical target).
    # Only a subsequently executed simulator trajectory can certify the action.
    witness_target: Callable | None = None


def _witness(path: Trajectory, nodes: dict, action, first: int, last: int) -> dict:
    return {
        "action": action,
        "trajectory": path.source,
        "interval": [first, last],
        "abstract_endpoints": [nodes[first], nodes[last]],
        "states": [asdict(s) for s in path.states[first : last + 1]],
        "controls": path.controls[first:last],
    }


def _find_witnesses(
    model: ActionModel, path: Trajectory, nodes: dict, missing: list, witnesses: list
) -> None:
    # Keep the latest occurrence of each possible source node, within THIS rollout.
    # A nonempty suffix of any length may realize the action, including a self-loop.
    seen: dict[Hashable, int] = {}
    for last, target in nodes.items():
        if not seen:
            seen[target] = last
            continue
        for action in tuple(missing):
            sources = (
                model.predecessors(action, target)
                if model.predecessors is not None
                else seen
            )
            for source in sources:
                if source in seen and model.permits(action, source, target):
                    witnesses.append(_witness(path, nodes, action, seen[source], last))
                    missing.remove(action)
                    break
        if not missing:
            break
        seen[target] = last


def _check_point_goal(
    model: ActionModel, entry: PointGoalInput, goal: dict
) -> str | None:
    """Compare the bound search destinations with the independently supplied task point."""
    nodes = model.abstract_goal
    goal.update(
        kind="target_point",
        point=entry.target_point,
        search_goals=sorted(nodes, key=repr) if isinstance(nodes, GoalNodes) else None,
    )
    if entry.target_point is None:
        return "missing_task_target"
    try:
        projected = model.project(entry.target_point)
        if projected is None:
            raise ValueError("The task target has no projected node")
        expected = GoalNodes([projected])
    except AmbiguousProjection as exc:
        goal["possible_cells"] = exc.nodes
        if isinstance(nodes, GoalNodes) and (
            len(nodes) != 1 or nodes.isdisjoint(exc.nodes)
        ):
            return "target_mismatch"
        return "ambiguous_target_projection"
    except EVALUATION_ERRORS as exc:
        goal["projection_error"] = str(exc)
        return "missing_target_projection"
    goal["projected"] = projected
    if not isinstance(nodes, GoalNodes):
        return "missing_abstract_goal" if nodes is None else "missing_search_target"
    if nodes != expected:
        return "target_mismatch"
    return None


def check_environment(
    model: ActionModel, entry: PhysicalState, trajectories: Sequence[Trajectory]
) -> dict:
    """Check the input root, the declared task goal, and one real segment per action."""
    required = list(model.actions)
    if len(set(required)) != len(required):
        raise ValueError("Action IDs must be unique within an explanation")
    goal: dict = {}
    missing = required.copy()
    evidence: dict = {
        "root": {"physical": asdict(entry), "mapped": None, "expected": model.root},
        "goal": goal,
        "required_actions": required,
        "missing_actions": missing,
        "witnesses": [],
        "attributed_policy_work": 0,
    }
    root_options: tuple[Hashable, ...] = ()
    try:
        mapped = model.project(entry.observation)
    except AmbiguousProjection as exc:
        evidence["root"]["possible_cells"] = exc.nodes
        if model.root not in exc.nodes:
            return {**evidence, "status": "rejected", "reason": "root_mismatch"}
        root_options = exc.nodes
        mapped = None
    except EVALUATION_ERRORS as exc:
        return {
            **evidence,
            "error": str(exc),
            "status": "unresolved",
            "reason": "missing_input_projection",
        }
    evidence["root"]["mapped"] = mapped
    if not root_options and mapped != model.root:
        return {**evidence, "status": "rejected", "reason": "root_mismatch"}

    def compare_goal(
        state: PhysicalState, node: Hashable, source: str, step: int, possible=()
    ) -> None:
        if model.abstract_goal is None or state.goal is None:
            goal["unknown"] += 1
            return
        try:
            labels = {
                _goal_label(model.abstract_goal(n)) for n in (possible or (node,))
            }
            if len(labels) != 1:
                goal["unknown"] += 1
                goal["ambiguous_boundary"] = True
                return
            predicted = labels.pop()
        except EVALUATION_ERRORS as exc:
            goal["unknown"] += 1
            goal.setdefault("predicate_error", str(exc))
            return
        goal["checked"] += 1
        if predicted != state.goal and "counterexample" not in goal:
            goal["counterexample"] = {
                "trajectory": source,
                "step": step,
                "observation": state.observation,
                "mapped": node,
                **({"possible_cells": possible} if possible else {}),
                "abstract": predicted,
                "task": state.goal,
            }

    target_reason = None
    if isinstance(entry, PointGoalInput):
        target_reason = _check_point_goal(model, entry, goal)
    else:
        goal.update(kind="predicate", checked=0, unknown=0)
        compare_goal(entry, mapped, "planning input", 0, root_options)
    compare_labels = goal["kind"] == "predicate"
    try:
        for path in trajectories:
            if not missing and not compare_labels:
                break
            nodes = {}
            for step, state in enumerate(path.states):
                try:
                    node = model.project(state.observation)
                except AmbiguousProjection as exc:
                    if compare_labels:
                        compare_goal(state, None, path.source, step, exc.nodes)
                    continue
                except EVALUATION_ERRORS as exc:
                    # An unreadable intermediate cannot serve as an endpoint.
                    # Its actual controls still belong to a segment spanning it.
                    if compare_labels:
                        goal["unknown"] += 1
                        goal.setdefault("projection_error", str(exc))
                    continue
                nodes[step] = node
                if compare_labels:
                    compare_goal(state, node, path.source, step)
            if missing:
                _find_witnesses(model, path, nodes, missing, evidence["witnesses"])
    except EVALUATION_ERRORS as exc:
        if "counterexample" not in goal and target_reason != "target_mismatch":
            return {
                **evidence,
                "error": str(exc),
                "status": "unresolved",
                "reason": "grounding_evaluation",
            }
    if target_reason == "target_mismatch":
        return {**evidence, "status": "rejected", "reason": target_reason}
    if "counterexample" in goal:
        return {**evidence, "status": "rejected", "reason": "goal_mismatch"}
    if root_options or target_reason:
        return {
            **evidence,
            "status": "unresolved",
            "reason": "ambiguous_root_projection" if root_options else target_reason,
        }
    if "projection_error" in goal:
        return {
            **evidence,
            "status": "unresolved",
            "reason": "grounding_evaluation",
            "error": goal["projection_error"],
        }
    if goal.get("unknown"):
        reason = (
            "missing_abstract_goal"
            if model.abstract_goal is None or "predicate_error" in goal
            else "missing_task_goal"
        )
        if goal.get("ambiguous_boundary"):
            reason = "ambiguous_goal_projection"
        return {**evidence, "status": "unresolved", "reason": reason}
    if missing:
        return {**evidence, "status": "unresolved", "reason": "witness_budget"}
    return {**evidence, "status": "supported"}


def joint_status(statuses: Iterable[str]) -> str:
    """Conjunction of tested requirements, with counterexamples taking precedence."""
    outcomes = set(statuses)
    if "rejected" in outcomes:
        return "rejected"
    if outcomes == {"supported"}:
        return "supported"
    if not outcomes or outcomes == {"not_executed"}:
        return "not_executed"
    if outcomes == {"untested"}:
        return "untested"
    return "unresolved"


def _coverage(records: list, previous: dict | None = None) -> tuple[dict, str]:
    """Combine roots/goals universally and action witnesses existentially."""
    required, witnessed = {}, {}
    conditions = []
    if previous:
        if previous["conditions"] != "not_executed":
            conditions.append(previous["conditions"])
        for action in previous["required_actions"]:
            required[json.dumps(action)] = action
        for certificate in previous["certificates"]:
            witnessed[json.dumps(certificate["action"])] = certificate
    for case, run, result in records:
        if not result:  # Check 1 withheld this invocation from Check 2.
            continue
        status = result["status"]
        # Lack of a witness here is the only obligation another run can discharge.
        conditions.append(
            "supported" if result.get("reason") == "witness_budget" else status
        )
        for action in result.get("required_actions", ()):
            required[json.dumps(action)] = action
        for witness in result.get("witnesses", ()):
            action = witness["action"]
            witnessed.setdefault(
                json.dumps(action),
                {
                    "action": action,
                    "case": case,
                    "call": run.get("call"),
                    "ordinal": run.get("ordinal"),
                    "trajectory": witness["trajectory"],
                    "interval": witness["interval"],
                    "abstract_endpoints": witness["abstract_endpoints"],
                },
            )
    missing = [a for k, a in required.items() if k not in witnessed]
    condition = joint_status(conditions)
    coverage = {
        "conditions": condition,
        "required_actions": list(required.values()),
        "witnessed_actions": [w["action"] for w in witnessed.values()],
        "certificates": list(witnessed.values()),
        "missing_actions": missing,
    }
    verdict = "unresolved" if condition == "supported" and missing else condition
    return coverage, verdict


def grounding_summary(episodes, site, identifiers, development=None) -> dict:
    """Phase-local results and cumulative verdicts for the same frozen candidates."""
    runs = [
        (episode.get("case"), r)
        for episode in episodes
        for r in episode["runs"]
        if r["site"] == site
    ]
    candidates = {}
    example: dict = {}
    priority = {"rejected": 3, "unresolved": 2, "supported": 1}
    for identifier in identifiers:
        check1 = joint_status(r["explanations"][identifier]["status"] for _, r in runs)
        evidence = [
            (case, r, r["explanations"][identifier].get("environment", {}))
            for case, r in runs
        ]
        for case, run, result in evidence:
            if priority.get(result.get("status", ""), 0) > priority.get(
                example.get("status", ""), 0
            ):
                example = {
                    "case": case,
                    "call": run.get("call"),
                    "candidate": identifier,
                    **{
                        k: result[k]
                        for k in (
                            "status",
                            "reason",
                            "goal",
                            "required_actions",
                            "abstract_goal_cell",
                            "root",
                            "missing_actions",
                        )
                        if k in result
                    },
                }
        local, check2 = _coverage(evidence)
        earlier = development[identifier] if development is not None else None
        total, through = (
            _coverage(evidence, earlier["coverage"]) if earlier else (local, check2)
        )
        history = ([earlier["check1"]] if earlier else []) + ([check1] if runs else [])
        combined = joint_status([joint_status(history), through])
        candidates[identifier] = {
            "check1": check1,
            "check2": check2,
            "coverage": total,
            "combined": combined,
        }
    # One stored route per producing invocation, independent of the number of candidates.
    observations = [
        {"case": case, "call": run["call"], **run["waypoint_mapping"]}
        for case, run in runs
        if "waypoint_mapping" in run
    ]
    waypoints = {}
    if observations:
        counts = Counter(o["status"] for o in observations)
        example_route = next(
            (o for o in observations if o["status"] == "mismatch"), None
        )
        waypoints["waypoint_mapping"] = {
            "counts": dict(counts),
            "example": example_route,
        }
    return {
        "runs": len(runs),
        "example": example,
        "candidates": candidates,
        **waypoints,
        **{
            f"{name}_supported": sum(
                c[name] == "supported" for c in candidates.values()
            )
            for name in ("check1", "check2", "combined")
        },
    }
