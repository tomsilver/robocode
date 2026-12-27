"""Ground grid coordinates in conversions used by the policy on development inputs."""

import copy
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from .grid_engine import is_cell
from .policy_domains import physical_observation
from .policy_grid_readout import axis_function, bind_input_cell, frozen_axis
from .policy_grounding import EVALUATION_ERRORS, AmbiguousProjection
from .policy_runner import (
    CallRecord,
    EpisodeTrace,
    PolicyProgram,
    RunRecord,
    Session,
    observe_episode,
)
from .policy_verify import GridExplanation
from .selectors import select

# Tie choices are expressed in grid coordinates, independent of world-axis direction.
TIE_RULES = ("lower", "upper", "even", "odd")
CENTER_TOLERANCE = 1e-7


def _owner(lower: int, rule: str) -> int:
    if rule == "lower":
        return lower
    if rule == "upper":
        return lower + 1
    return lower if lower % 2 == int(rule == "odd") else lower + 1


@dataclass(frozen=True)
class AffineGrid:
    """World coordinates of cell (0,0) and the two cell-to-world basis vectors."""

    origin: tuple
    axes: tuple
    # The historical, explicitly constructed chart uses Python's nearest-even rule.
    boundary: tuple = ("even", "even")
    # World-coordinate uncertainty in the fitted origin and each basis vector.
    fit_error: tuple = ()
    input_axes: tuple = ()

    @classmethod
    def from_rule(cls, rule: dict) -> "AffineGrid":
        """Old frozen charts retain their original tie semantics."""
        readout = rule.get("input_readout")
        if readout is not None and not (
            isinstance(readout, dict)
            and isinstance(readout.get("site"), str)
            and readout["site"]
            and isinstance(readout.get("axes"), (tuple, list))
            and len(readout["axes"]) == 2
        ):
            raise ValueError(
                "A grid input readout needs a source site and two expressions"
            )
        return cls(
            rule["origin"],
            rule["axes"],
            rule.get("boundary", ("even", "even")),
            rule.get("fit_error", ()),
            readout["axes"] if readout else (),
        )

    def __post_init__(self) -> None:
        # Canonicalize JSON lists so a loaded chart can key shared replays.
        object.__setattr__(self, "origin", tuple(self.origin))
        object.__setattr__(self, "axes", tuple(tuple(axis) for axis in self.axes))
        if len(self.axes) != 2 or not all(
            len(p) == 2 and all(math.isfinite(x) for x in p)
            for p in (self.origin, *self.axes)
        ):
            raise ValueError("A grid projection needs three finite planar vectors")
        if (
            not isinstance(self.boundary, (tuple, list))
            or len(self.boundary) != 2
            or any(owner not in (*TIE_RULES, "unknown") for owner in self.boundary)
        ):
            raise ValueError("A grid needs one boundary convention for each axis")
        object.__setattr__(self, "boundary", tuple(self.boundary))
        if self.fit_error and (
            len(self.fit_error) != 3
            or not all(math.isfinite(e) and e >= 0 for e in self.fit_error)
        ):
            raise ValueError("Invalid grid fit uncertainty")
        object.__setattr__(self, "fit_error", tuple(self.fit_error))
        object.__setattr__(
            self, "input_axes", tuple(frozen_axis(e) for e in self.input_axes)
        )
        if self.determinant == 0:
            raise ValueError("Grid axes must be independent")

    @property
    def determinant(self) -> float:
        """Signed area of one grid cell."""
        (a, b), (c, d) = self.axes
        return a * d - b * c

    def coordinates(self, point: Sequence) -> tuple[float, float]:
        """Invert the chart, preserving continuous configuration coordinates."""
        (a, b), (c, d) = self.axes
        x, y = point[0] - self.origin[0], point[1] - self.origin[1]
        if b == 0 and c == 0:
            return x / a, y / d
        return (d * x - c * y) / self.determinant, (a * y - b * x) / self.determinant

    def project(self, point: Sequence) -> tuple[int, int]:
        """The nearest integer in each grid coordinate."""

        i, j = self.coordinates(point)
        errors = (0.0, 0.0)
        if self.fit_error:
            origin, step_i, step_j = self.fit_error
            world_error = origin + abs(i) * step_i + abs(j) * step_j
            (a, b), (c, d) = self.axes
            factor = world_error / abs(self.determinant)
            errors = (
                factor * (abs(d) + abs(c)) + math.ulp(i),
                factor * (abs(a) + abs(b)) + math.ulp(j),
            )

        def cells(coordinate: float, rule: str, error: float) -> tuple[int, ...]:
            if error >= 0.5:
                raise ValueError(
                    "Grid fit cannot distinguish adjacent cells at this position"
                )
            nearest = round(coordinate)
            lower = math.floor(coordinate)
            distance = abs(coordinate - nearest)
            if 0.5 - distance > error:
                return (nearest,)
            if error or rule == "unknown":
                return lower, lower + 1
            return (_owner(lower, rule),)

        xs, ys = map(cells, (i, j), self.boundary, errors)
        if len(xs) * len(ys) > 1:
            if self.input_axes:
                cell = tuple(axis_function(expr)(point) for expr in self.input_axes)
                if is_cell(cell) and cell[0] in xs and cell[1] in ys:
                    return cast(tuple[int, int], cell)
            raise AmbiguousProjection(tuple((x, y) for x in xs for y in ys))
        return xs[0], ys[0]

    def point(self, i: float, j: float) -> tuple:
        """Map a grid cell or continuous planar configuration to world coordinates."""
        return tuple(
            self.origin[k] + i * self.axes[0][k] + j * self.axes[1][k] for k in (0, 1)
        )

    def matches(self, cell, point) -> bool:
        """Use the same numerical tolerance for fitting and frozen replay."""
        return math.dist(self.point(*cell), point) <= CENTER_TOLERANCE

    def disagreement(self, pairs: Iterable[tuple]) -> dict | None:
        """Return the first observed conversion that contradicts the frozen chart."""
        for cell, point in pairs:
            if not self.matches(cell, point):
                return {"cell": cell, "predicted": self.point(*cell), "observed": point}
        return None

    def agrees(self, other: "AffineGrid") -> bool:
        """An affine grid is determined by its origin and two basis points."""
        return all(self.matches(c, other.point(*c)) for c in ((0, 0), (1, 0), (0, 1)))


def _fit_grid_chart(pairs: list) -> AffineGrid | None:
    """Determine an affine map from three noncollinear cells and check every pair."""
    if not pairs:
        return None
    (x, y), origin_point = pairs[0]
    basis = None
    for (i, j), point in pairs[1:]:
        dx, dy = i - x, j - y
        if dx == dy == 0:
            continue
        delta = tuple(b - a for a, b in zip(origin_point, point))
        if basis is None:
            basis = (dx, dy, delta)
            continue
        u, v, first = basis
        det = u * dy - v * dx
        if not det:
            continue
        axis_i = tuple((a * dy - b * v) / det for a, b in zip(first, delta))
        axis_j = tuple((b * u - a * dx) / det for a, b in zip(first, delta))
        origin = tuple(
            p - x * a - y * b for p, a, b in zip(origin_point, axis_i, axis_j)
        )
        chart = AffineGrid(origin, (axis_i, axis_j))
        # Propagate the observed center residuals and float spacing through
        # the same two-by-two solve. Each bound is measured in world units.
        error = 0.0
        for cell, measured in pairs:
            residual = math.dist(chart.point(*cell), measured)
            if not residual <= CENTER_TOLERANCE:
                return None
            error = max(error, residual, math.ulp(measured[0]), math.ulp(measured[1]))
        step_i = error * (abs(dy) + abs(v) + abs(dy - v)) / abs(det)
        step_j = error * (abs(u) + abs(dx) + abs(u - dx)) / abs(det)
        fit_error = error + abs(x) * step_i + abs(y) * step_j, step_i, step_j
        return AffineGrid(origin, (axis_i, axis_j), fit_error=fit_error)
    return None


def returned_path_rule(runs: list) -> dict:
    """Fit the stored route across all producing expressions in the development runs."""
    rows = [r.capture.projected_paths for r in runs if r.capture.returned_cell_path]
    roles = [{p.attribute for p in paths} for paths in rows]
    common = set.intersection(*roles) if roles else set()
    fits = []
    for attribute in sorted(common, key=lambda a: a or ""):
        paths = [p for row in rows for p in row if p.attribute == attribute]
        pairs = [pair for path in paths for pair in path.pairs()]
        try:
            chart = _fit_grid_chart(pairs)
        except EVALUATION_ERRORS:
            continue
        if chart is not None:
            fits.append((attribute, min(p.site for p in paths), chart))
    if not fits:
        return {"kind": "unavailable", "reason": "missing_projection"}
    _, site, chart = fits[0]
    if any(not chart.agrees(other) for _, _, other in fits[1:]):
        return {"kind": "unavailable", "reason": "ambiguous_projection"}
    attributes = [name for name, _, _ in fits if name is not None]
    return {
        "kind": "affine-grid",
        "origin": chart.origin,
        "axes": chart.axes,
        "fit_error": chart.fit_error,
        # Keep a development source location as the label for the frozen plan readout.
        "returned_path_readout": site,
        **({"returned_path_attributes": attributes} if attributes else {}),
    }


def waypoint_mapping(part: dict, run: RunRecord, call: CallRecord) -> dict | None:
    """Compare this search's stored waypoints with the frozen physical grid."""
    grounding = part["grounding"]
    rule = grounding["rule"]
    if rule["kind"] != "affine-grid" or not run.capture.returned_cell_path:
        return None
    attributes = rule.get("returned_path_attributes")
    source = rule.get("returned_path_readout")
    if attributes is None and source:
        # Older banks named the receiving attribute only in the output or plan rules.
        attributes = (
            grounding.get("returned_path_outputs")
            or [
                r["attribute"]
                for r in part.get("plan_rules", ())
                if r["function"] == source
            ]
            or None
        )
    chart = AffineGrid.from_rule(rule)
    paths = [
        path
        for path in run.capture.projected_paths
        if attributes is None or path.attribute in attributes
    ]
    unreadable = None
    for path in paths:
        try:
            mismatch = chart.disagreement(path.pairs())
        except EVALUATION_ERRORS as exc:
            unreadable = {"status": "unresolved", "site": path.site, "error": str(exc)}
            continue
        if mismatch:
            return {
                "status": "mismatch",
                "site": path.site,
                "attribute": path.attribute,
                **mismatch,
            }
    if unreadable:
        return unreadable
    # A nonempty return and cache without a traceable conversion provide no comparison.
    expected = (
        attributes
        if attributes is not None
        else (call.plans_after if source and not paths else ())
    )
    seen = {path.attribute for path in paths}
    missing = sorted(
        name for name in expected if name not in seen and call.plans_after.get(name)
    )
    if missing:
        return {"status": "unresolved", "attributes": missing}
    if paths:
        return {"status": "matched", "sites": sorted({path.site for path in paths})}
    return None


def _model_projection(
    explanations: Sequence[GridExplanation], runs: list[RunRecord]
) -> dict:
    """Fit one affine chart from cell conversions inside a mapped obstacle test."""
    models = {e.mapping.model for e in explanations if e.spec.model == "own"}
    observations = [r.capture.model_points for r in runs]
    keys = sorted({key for row in observations for key in row if key[0] in models})
    fits = []
    for key in keys:
        samples = [row[key] for row in observations if key in row]
        if any(sample is None for sample in samples):
            continue
        pairs = [pair for sample in samples if sample for pair in sample.items()]
        if not pairs:
            continue
        try:
            chart = _fit_grid_chart(pairs)
        except EVALUATION_ERRORS:
            continue
        if chart is not None:
            fits.append((key, chart))
    if not fits:
        return {"kind": "unavailable", "reason": "missing_projection"}
    chart = fits[0][1]
    if any(not chart.agrees(other) for _, other in fits[1:]):
        return {"kind": "unavailable", "reason": "ambiguous_projection"}
    readouts: dict[str, list[str]] = {}
    for (name, site), _ in fits:
        readouts.setdefault(name, []).append(site)
    return {
        "kind": "affine-grid",
        "origin": chart.origin,
        "axes": chart.axes,
        "fit_error": chart.fit_error,
        "model_readouts": readouts,
    }


@dataclass
class GridInputSample:
    """Pre-call state and random streams for probing one real development search."""

    program: PolicyProgram
    domain: Any
    policy: Any
    state: Any
    extra: tuple
    method: str
    clock: float
    streams: tuple | None
    ordinal: int

    def roots_at(self, site: str, selectors: list[str], point: tuple) -> tuple | None:
        """Read the root and its source for a perturbed robot observation."""

        class AtRoot(Exception):
            """Ends the copied policy call as soon as the mapped loop is reached."""

        conversions: dict[int, tuple] = {}

        def observe(conversion_site, expression, result, frame):
            axes = bind_input_cell(expression, frame, point)
            if (
                axes is not None
                and tuple(axis_function(expr)(point) for expr in axes) == result
            ):
                # Keep the tuple alive. Equality alone would also match unused helpers.
                conversions[id(result)] = (result, (conversion_site, axes))

        def first_visit(run, values):
            if (run.site, run.ordinal) == (site, self.ordinal):
                raise AtRoot(tuple(select(values, key) for key in selectors))

        program = self.program
        previous = program.probe_random_state
        try:
            state = self.domain.copy_state(self.state)
            self.domain.set_robot_xy(state, point)
            if tuple(physical_observation(self.domain, state)) != point:
                return None
            session = Session(capture=False, clock=self.clock, watch_random=False)
            session.on_first_visit = first_visit
            session.on_input_cell = observe
            program.probe_random_state = self.streams
            program.call(
                copy.deepcopy(self.policy),
                self.method,
                (state, *self.extra),
                session,
            )
        except AtRoot as found:
            roots = found.args[0]
            if roots and all(is_cell(root) and root == roots[0] for root in roots):
                sources = {conversions.get(id(root), (None, None))[1] for root in roots}
                return roots[0], sources.pop() if len(sources) == 1 else None
        except EVALUATION_ERRORS:
            pass
        finally:
            program.probe_random_state = previous
        return None


def development_traces(
    program: PolicyProgram, domain: Any, cases: Sequence[tuple], *, probe_inputs: bool
) -> tuple[dict[tuple, EpisodeTrace], dict[str, list[GridInputSample]]]:
    """Keep the first actual invocation per loop and case for grid-input probes."""
    traces: dict[tuple, EpisodeTrace] = {}
    inputs: dict[str, list[GridInputSample]] = {}
    firsts: dict[str, GridInputSample] = {}

    def remember(call, policy, state, extra, _after):
        for run in call.runs:
            if run.site not in firsts and program.sites[run.site]["kind"] == "loop":
                firsts[run.site] = GridInputSample(
                    program,
                    domain,
                    policy,
                    state,
                    extra,
                    call.method,
                    call.clock,
                    program.probe_random_state,
                    run.ordinal,
                )

    probe = probe_inputs and callable(getattr(domain, "set_robot_xy", None))
    for case in cases:
        firsts.clear()
        traces[case] = observe_episode(
            program, domain, case, after_call=remember if probe else None
        )
        for site, sample in firsts.items():
            inputs.setdefault(site, []).append(sample)
    return traces, inputs


def boundary_rules(
    chart: AffineGrid,
    explanations: Sequence[GridExplanation],
    inputs: Sequence[GridInputSample],
) -> dict:
    """Bind the input conversion and compare edge owners on the same probes."""
    site = explanations[0].mapping.site
    selectors = sorted({e.mapping.root for e in explanations})
    owners = [set(TIE_RULES), set(TIE_RULES)]
    readouts: set = set()
    crossed: set[int] = set()
    for sample in inputs:
        try:
            observation = physical_observation(sample.domain, sample.state)
            i, j = (round(v) for v in chart.coordinates(observation))
        except EVALUATION_ERRORS:
            continue
        for axis, (di, dj) in enumerate(((1, 0), (0, 1))):
            for x, y in ((i - di, j - dj), (i, j)):
                low, high = (x, y), (x + di, y + dj)
                lower = low[axis]
                probes = [
                    sample.roots_at(
                        site, selectors, chart.point(x + offset * di, y + offset * dj)
                    )
                    for offset in (0.5 - 2**-16, 0.5, 0.5 + 2**-16)
                ]
                readouts.update(probe[1] for probe in probes if probe is not None)
                before, on_edge, after = [
                    probe[0] if probe else None for probe in probes
                ]
                if before != low or after != high or on_edge is None:
                    continue
                crossed.add(axis)
                owners[axis].intersection_update(
                    rule
                    for rule in TIE_RULES
                    if on_edge == (low if _owner(lower, rule) == lower else high)
                )
    result: dict = {
        "boundary": tuple(
            next(iter(rules)) if len(rules) == 1 else "unknown" for rules in owners
        )
    }
    if (
        chart.fit_error
        and len(crossed) == 2
        and len(readouts) == 1
        and None not in readouts
    ):
        conversion_site, axes = readouts.pop()
        result["input_readout"] = {"site": conversion_site, "axes": axes}
    return result


def grid_coordinate_rule(
    explanations: Sequence[GridExplanation], runs: list[RunRecord], returned: dict
) -> dict:
    """Reconcile conversions used in stored routes and the search's obstacle test."""
    modeled = _model_projection(explanations, runs)
    evidence = (returned, modeled)
    if any(rule.get("reason") == "ambiguous_projection" for rule in evidence):
        return {"kind": "unavailable", "reason": "ambiguous_projection"}
    fits = [rule for rule in evidence if rule["kind"] == "affine-grid"]
    if not fits:
        return {"kind": "unavailable", "reason": "missing_projection"}
    chart = AffineGrid.from_rule(fits[0])
    if any(not chart.agrees(AffineGrid.from_rule(rule)) for rule in fits[1:]):
        return {"kind": "unavailable", "reason": "ambiguous_projection"}
    rule = dict(fits[0])
    if "model_readouts" in modeled:
        rule["model_readouts"] = modeled["model_readouts"]
    return rule
