"""Per-part banks on development episodes, frozen, then validated.

A part is a loop, a self-recursive function or a library graph-search call; a run is
one execution of it. Bindings come from value shapes at each run's first checkpoint,
never from names. Explanations that match every
development run and pass sampled paired edits form the part's bank, which is frozen with
the validation episodes before any of them is executed. Accounting follows the agreed
rules: effort is summed over an episode's runs, depth is a maximum, planning events are
counted, the planned share of actions is a fraction, and coverage is kept separate.
"""

# Exact built-in types are the restricted value language.
# pylint: disable=unidiomatic-typecheck

import hashlib
import itertools
import json
import math
import random
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .grid_engine import (
    EIGHT,
    FOUR,
    GRAMMAR,
    MODELS,
    GridSearch,
    GridSpec,
    is_cell,
)
from .policy_causality import (
    CHAIN_RULES,
    Binding,
    PlanRule,
    check_plan_chain,
    detour_edits,
    finish_chains,
    plan_bindings,
)
from .policy_fit import fit_role
from .policy_grid_coordinates import (
    AffineGrid,
    development_traces,
    returned_path_rule,
    waypoint_mapping,
)
from .policy_grounding import grounding_summary
from .policy_grounding_adapters import (
    PROTOCOL,
    EpisodeGrounding,
    grounding_domain,
    site_groundings,
    validate_rule,
)
from .policy_rrt import (
    RRT_GRAMMAR,
    RrtExplanation,
    compare_rrt,
    fewest_read,
    mostly_read,
    rrt_bindings,
    rrt_from_data,
    rrt_proposals,
)
from .policy_rrt_grounding import RRT_RULES
from .policy_rrt_plans import (
    TREE_READOUT,
    check_tree_chain,
    check_tree_edit,
    on_tree_path,
    tree_detours,
)
from .policy_runner import (
    CallRecord,
    PolicyProgram,
    RunRecord,
    boolean_grid,
    run_episode,
)
from .policy_task_execution import ReturnedPathOutput
from .policy_verify import (
    ROTATION_COSINE,
    WORLD_SHIFT,
    GridExplanation,
    GridMapping,
    check_edit,
    choose_edits,
    compare_run,
    execute_edit,
    explanation_data,
    explanation_from_data,
    follow_probe,
    link_plan,
    point_functions,
    readout_shape,
)
from .policy_worklist import (
    SCAN_DEPTH,
    SCAN_LIMIT,
    scan_runs,
    unreadable_reason,
    worklist_signature,
)
from .selectors import inventory, parse, select


def digest(value: dict) -> str:
    """Hash a portable JSON manifest, independent of dictionary insertion order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def compare(explanation, run: RunRecord) -> tuple[dict, object]:
    """Step an explanation's engine beside a run: a grid search or a sampling tree."""
    if isinstance(explanation, RrtExplanation):
        return compare_rrt(explanation, run)
    return compare_run(explanation, run)


def load_explanation(data: dict):
    """A frozen explanation of either family."""
    if data.get("family") == "rrt":
        return rrt_from_data(data)
    return explanation_from_data(data)


def mapping_paths(explanation) -> tuple[str, ...]:
    """Every value an explanation's mapping reads."""
    if isinstance(explanation, RrtExplanation):
        return explanation.mapping.selectors
    m = explanation.mapping
    bound = explanation.depth_limit if isinstance(explanation.depth_limit, str) else ""
    counter = explanation.selection_guard.counter if explanation.selection_guard else ""
    return tuple(
        s
        for s in (
            m.root,
            m.frontier,
            m.parents,
            m.costs,
            m.goal,
            m.model,
            bound,
            counter,
        )
        if s
    )


def sampling(part: dict) -> bool:
    """A part explained as a sampling tree (RRT): its probes move tree nodes and
    its plans are read out of the tree path (policy_rrt_plans)."""
    return any(isinstance(e, RrtExplanation) for e in part.get("explanations", ()))


RUN_SELECTION = (
    "per part and episode, at most `probed_runs` runs: first the last run of each "
    "call that stored a new non-empty plan (from an uninstrumented pass), then "
    "seeded draws among the rest"
)
SELECTION_RULE = (
    "Largest development mean M over the part's runs; identifier breaks ties"
)
SEARCH_PARTS = ("search", "no_explanation")
# A loop the grammar cannot bind that still shows a worklist, or that could not
# be fully inspected: unknown, never zero.
UNREADABLE = "unreadable_loop"
LOOP_RULES = (
    "every while loop is a part, and so is every for loop no other loop of its "
    "function encloses, and every function that calls itself (its runs are "
    "outermost calls; each call's arguments are one visit); a call to a library "
    "graph search (scipy.sparse.csgraph, networkx or skimage.graph path "
    "searches) is a part that is always unreadable. "
    "numpy numbers are recorded as plain numbers; a list, deque, set or dict of "
    "objects that holds no lists or dicts is followed by item identity; any other "
    "unrecorded list, dict, deque, set or tuple holding one is omitted data once "
    "the items it holds at any level (by value, objects by identity) change; "
    "a loop with no grammar binding is unreadable if container data was omitted, "
    "a container gains and loses items, a growing sequence has a possible "
    "advancing integer read cursor (one the loop's code reads), or a 2-D "
    "boolean grid changes only by growing by its own neighbours, at least three "
    "times in one run (a wavefront), a for loop's own list (`for x in xs`, "
    "`enumerate(xs)`) grows while it is iterated, or a pass that draws random "
    "numbers (as the innermost running part) also changes state snapshots do not "
    "hold and that can hold many items (a numeric numpy array of more than 64 "
    "numbers, or a container, big array or object among the attributes of the "
    "policy's own objects); inspection limits also make it "
    f"unreadable (depth {SCAN_DEPTH}, {SCAN_LIMIT} containers and integer "
    "candidates per snapshot). Variables that cannot carry items between "
    "iterations are not inspected: for-statement variables, variables whose first "
    "use in the body rebuilds them from a new value, variables every read of "
    "which follows a rebinding earlier in the same iteration, and variables an "
    "explained search nested in the loop maps. These are bounded representation checks. "
    "Validation runs of not-search-shaped parts are re-checked the same way"
)
BANK_SCHEMA = 14
LIBRARY = "library_search"
# A call following a cached plan takes the strongest evidence among the plan
# versions it follows, in this order.
FOLLOWED = {
    "supported": "followed_witnessed_plan",
    "unresolved": "followed_unresolved_plan",
    "rejected": "followed_disproved_plan",
    "unmatched": "followed_unmatched_plan",
}
CALL_CATEGORIES = (
    "ran_search",
    *FOLLOWED.values(),
    "unresolved_loop",
    "neither",
)
EFFORT = (
    "expansion_events",
    "N",
    "generated_alternatives",
    "reexpansions",
    "cost_improvements",
)
DEPTH = ("max_expanded_depth", "max_discovery_depth")
# Totals withheld when a search-shaped run is unresolved. Each keeps its explained
# part (`explained_only_*`), a lower bound: an unknown run can only add to it.
WITHHELD = (
    "planning_events",
    *EFFORT,
    *DEPTH,
    "attributed_expansion_events",
    "initialization_expansion_events",
    "searching_decisions",
    "planning_rate",
    "prev_planning_score",
)
# Per searching decision; summarized per episode and pooled across episodes.
DECISION_STATS = ("squares", "floor", "searches")


def decisions(
    runs: list[dict], frozen_parts: dict | None = None
) -> tuple[list[dict], int, int]:
    """Searching decisions, stuck searches, and calls whose searches all got stuck.

    A decision is one policy call. Each supported grid search run counts M = N - 1
    squares, the distinct states it expanded beyond its own start (the start is
    subtracted once per search, since every search starts afresh); a sampling tree
    (RRT) counts M = the nodes it added to its trees, roots excluded. A run with
    M = 0 is stuck: it never left its start. A searching decision is a
    call with at least one run that got beyond its start; its squares, floor
    (cells times the area from each site's physical grid) and searches are summed
    over those runs. A missing grid leaves the decision's area unknown, including
    when an older report recorded an unverified cell size from a policy helper.
    """
    cell_areas = {}
    for site, part in (frozen_parts or {}).items():
        rule = part.get("grounding", {}).get("rule", {})
        if rule.get("kind") == "affine-grid":
            cell_areas[site] = abs(AffineGrid.from_rule(rule).determinant)
    by_call: dict[int, dict] = {}
    stuck, stuck_calls = 0, set()
    for run in runs:
        if run["status"] != "supported":
            continue
        features = run["features"]
        squares = max(features.get("M", features["N"] - 1), 0)
        if squares == 0:
            stuck += 1
            stuck_calls.add(run["call"])
            continue
        decision = by_call.setdefault(
            run["call"],
            {"call": run["call"], "squares": 0, "floor": 0.0, "searches": 0},
        )
        decision["squares"] += squares
        decision["searches"] += 1
        area = cell_areas.get(run.get("site"))
        if area is None or features.get("unit", "square") != "square":
            decision["floor"] = None
        elif decision["floor"] is not None:
            decision["floor"] += squares * area
    return (
        [by_call[call] for call in sorted(by_call)],
        stuck,
        len(stuck_calls - set(by_call)),
    )


def spread(values: list) -> dict | None:
    """Mean, median, min and max; None when empty or when any value is unknown."""
    if not values or any(v is None for v in values):
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "mean": sum(ordered) / len(ordered),
        "median": median,
        "min": ordered[0],
        "max": ordered[-1],
    }


def decision_spreads(found: list[dict]) -> dict:
    """Per-decision squares, floor and searches, each as a spread."""
    return {
        f"{key}_per_decision": spread([d[key] for d in found]) for key in DECISION_STATS
    }


@dataclass(frozen=True)
class PolicyLimits:
    """Explicit bounds on proposals, inventories and sampled probes."""

    candidates: int = 6000
    bindings: int = 64
    mapping_depth: int = 3
    selectors: int = 1024
    edits_per_run: int = 5
    probed_runs: int = 8

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < (0 if name == "mapping_depth" else 1):
                raise ValueError("Budgets must be positive integers")
        if self.mapping_depth > 4:
            raise ValueError("Mapping depth must be between zero and four")


def _read_names(program: PolicyProgram, site: str) -> frozenset | None:
    """Variables the part's code reads (None for sites recorded before schema 12)."""
    read = program.sites[site].get("read")
    return None if read is None else frozenset(read)


def ignored_names(program: PolicyProgram, site: str, parts: dict) -> frozenset:
    """Variables that cannot hold this loop's own worklist.

    Its per-iteration variables, and the variables an explained search nested
    inside it (same function) maps: that search accounts for them.
    """
    names = set(program.sites[site].get("fresh", ()))
    for other, part in parts.items():
        if other == site or part["status"] != "search":
            continue
        parent = program.sites[other].get("parent")
        while parent is not None and parent != site:
            parent = program.sites[parent].get("parent")
        if parent != site:
            continue
        for explanation in part["explanations"]:
            names.update(parse(s)[0] for s in mapping_paths(explanation))
    return frozenset(names)


def _returns_bool(function, cell) -> bool:
    try:
        return type(function(cell)) is bool
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def _one_entry(value, root, sizes) -> bool:
    """A frontier holding one (priority, ..., root) entry; extra numbers break ties."""
    return (
        type(value) in (list, deque)
        and len(value) == 1
        and type(value[0]) is tuple
        and len(value[0]) in sizes
        and all(type(x) in (int, float) for x in value[0][:-1])
        and value[0][-1] == root
    )


def grid_bindings(runs: list[RunRecord], limits: PolicyLimits) -> tuple[list, dict]:
    """Shape-only role candidates, common to every development run of a part."""
    firsts, cut = [], []
    for run in runs:
        _, values = next(run.capture.frames())
        found, truncated = inventory(values, limits.mapping_depth, limits.selectors)
        if truncated:
            cut.append(run.ordinal)
        firsts.append((found, run.capture.callables))
    common = sorted(set.intersection(*(set(found) for found, _ in firsts)))
    named = sorted(set.intersection(*(set(c) for _, c in firsts)))
    roles: list[dict] = []
    limited = False
    for root in common:
        roots = [found[root] for found, _ in firsts]
        if not all(is_cell(v) for v in roots):
            continue

        def paths(test, root=root, roots=roots) -> list[str]:
            return [
                p
                for p in common
                if p != root
                and all(test(found[p], r) for (found, _), r in zip(firsts, roots))
            ]

        pairs = paths(lambda v, r: _one_entry(v, r, (2,)))
        tagged = paths(lambda v, r: _one_entry(v, r, range(3, 8)))
        states = paths(lambda v, r: type(v) in (list, deque) and list(v) == [r])
        walks = paths(
            lambda v, r: type(v) in (list, deque)
            and len(v) == 1
            and type(v[0]) in (tuple, list)
            and len(v[0]) == 1
            and is_cell(v[0][0])
            and v[0][0] == r
        )
        # The root's parent entry is None, or absent as in the PDF's algorithm
        # ("store no parent for it").
        parents = [
            (p, "none") for p in paths(lambda v, r: type(v) is dict and v == {r: None})
        ] + [(p, "absent") for p in paths(lambda v, r: type(v) is dict and not v)]
        costs = paths(
            lambda v, r: type(v) is dict
            and len(v) == 1
            and r in v
            and type(v[r]) in (int, float)
            and v[r] == 0
        )
        goals = paths(lambda v, r: is_cell(v))
        models = [
            n
            for n in named
            if all(_returns_bool(c[n], r) for (_, c), r in zip(firsts, roots))
        ]
        readouts = [
            n
            for n in named
            if all(readout_shape(c[n], r) for (_, c), r in zip(firsts, roots))
        ]
        # A boolean array the run already holds, indexed by the root cell.
        grids = paths(
            lambda v, r: boolean_grid(v)
            and v.ndim == 2
            and 0 <= r[0] < v.shape[0]
            and 0 <= r[1] < v.shape[1]
        )
        for layout, frontiers in (
            ("pairs", pairs),
            ("tagged", tagged),
            ("states", states),
            ("paths", walks),
        ):
            for frontier, (parent, root_parent), cost in itertools.product(
                frontiers,
                [("", "none")] if layout == "paths" else parents,
                [""] if layout == "paths" else costs,
            ):
                if layout == "paths" and not all(
                    r.scans_frontier(frontier) for r in runs
                ):
                    continue
                if len(roles) == limits.bindings:
                    limited = True
                    break
                roles.append(
                    {
                        "root": root,
                        "frontier": frontier,
                        "parents": parent,
                        "root_parent": root_parent,
                        "costs": cost,
                        "layout": layout,
                        "goals": goals,
                        "models": models,
                        "grids": grids,
                        "readouts": readouts,
                    }
                )
    audit = {"inventory_cut_runs": cut, "binding_limit": limited}
    return roles, audit


# Fitted ingredients that equal a v1 menu item are written as that item, so the
# same explanation never appears under two identities.
_MENU_MOVES = {
    tuple((di, dj, math.hypot(di, dj)) for di, dj in offsets): size
    for offsets, size in ((FOUR, 4), (EIGHT, 8))
}
_MENU_HEURISTICS = {
    ("euclidean", (1.0,)): "euclidean",
    ("octile", (1.0, 1.0)): "manhattan",
}


def grid_specifications(
    layout: str, root_parent: str = "none", fit: dict | None = None, goal: str = ""
) -> Iterator[GridSpec]:
    """The finite ingredient grammar for one frontier layout.

    Without `fit`, these are the grid-priority-v1 menu items (4/8 neighbors with
    straight-line step costs; straight-line or city-block heuristics). With `fit`,
    the move table, heuristic and entry fields proposed from development runs
    replace those menu items; every other choice is enumerated the same way.
    """
    selections = {
        "pairs": ("min", "fifo", "lifo"),
        "tagged": ("min",),
        "states": ("fifo", "lifo"),
        "paths": ("fifo", "lifo"),
    }[layout]
    if fit is None:
        priorities: tuple = (
            (
                ("g", "none", "", ()),
                ("g+h", "euclidean", "", ()),
                ("g+h", "manhattan", "", ()),
                ("h", "euclidean", "", ()),
                ("h", "manhattan", "", ()),
            )
            if layout in ("pairs", "tagged")
            else (("g", "none", "", ()),)
        )
        neighborhoods: tuple = (4, 8)
        extra: dict = {}
    else:
        fitted = []
        for p, form, coef in fit["heuristics"].get(goal, []):
            menu = _MENU_HEURISTICS.get((form, coef))
            if p == "g":
                fitted.append((p, "none", "", ()))
            elif menu:
                fitted.append((p, menu, "", ()))
            else:
                fitted.append((p, "fitted", form, coef))
        priorities = tuple(
            dict.fromkeys([("g", "none", "", ()), *fitted])
            if layout in ("pairs", "tagged")
            else [("g", "none", "", ())]
        )
        size = _MENU_MOVES.get(fit["moves"])
        neighborhoods = (size,) if size else (0,)
        extra = {"moves": () if size else fit["moves"], "fields": fit["fields"]}
    for selection, (priority, heuristic, h_form, h_coef) in itertools.product(
        selections, priorities
    ):
        stale_rules: tuple[str, ...] = ("reexpand",)
        if selection == "min":
            stale_rules += ("skip",)
            if extra.get("fields"):
                stale_rules += ("skip_worse_cost",)
        elif layout == "pairs" and priority == "g":
            stale_rules += ("skip_changed_cost",)
        for (
            root_priority,
            timing,
            relaxation,
            stale,
            neighborhood,
            model,
        ) in itertools.product(
            ("zero",) if priority == "g" else ("zero", "rule"),
            (
                ("selection", "generation")
                if layout == "paths"
                else ("selection", "generation", "none")
            ),
            ("tree",) if layout == "paths" else ("first", "improve"),
            stale_rules,
            neighborhoods,
            MODELS,
        ):
            sources = ("costs", "entry") if extra.get("fields") else ("costs",)
            for corners, g_source in itertools.product(("cut", "no_cut"), sources):
                try:
                    yield GridSpec(
                        selection,
                        priority,
                        heuristic,
                        root_priority,
                        timing,
                        relaxation,
                        stale,
                        neighborhood,
                        model,
                        layout,
                        h_form=h_form,
                        h_coef=h_coef,
                        corners=corners,
                        root_parent=root_parent,
                        g_source=g_source,
                        **extra,
                    )
                except ValueError:
                    continue


def _model_paths(role: dict, model: str) -> list[str]:
    if model == "own":
        return role["models"]
    if model in ("grid_free", "grid_blocked"):
        return role["grids"]
    return [""]


def proposals(
    site: str,
    roles: list[dict],
    fits: list[dict] | None = None,
    guard_margins: tuple = (),
) -> Iterator[GridExplanation]:
    """Every bounded ingredient/binding combination; no names are consulted.

    Ingredients fitted on development runs come first (one set per binding and
    goal), then the fixed menu. Both are verified the same way.
    """
    chosen: list[dict | None] = list(fits) if fits else [None] * len(roles)
    seen: set = set()
    for explanation in _proposals(site, roles, chosen):
        if explanation.identifier not in seen:
            seen.add(explanation.identifier)
            yield explanation
            if explanation.spec.stale == "skip_worse_cost":
                for margin in guard_margins:
                    yield replace(
                        explanation, spec=replace(explanation.spec, stale_margin=margin)
                    )


def _proposals(site: str, roles: list[dict], fits: list) -> Iterator[GridExplanation]:
    for role, fit in zip(roles, fits):
        if fit is None or fit["moves"] is None:
            continue
        for goal in role["goals"] or [""]:
            for spec in grid_specifications(
                role["layout"], role["root_parent"], fit, goal
            ):
                if spec.needs_goal and not goal:
                    continue
                uses_goal = spec.needs_goal or spec.heuristic == "fitted"
                for model in _model_paths(role, spec.model):
                    if not uses_goal and goal != (role["goals"] or [""])[0]:
                        continue
                    yield GridExplanation(
                        spec,
                        GridMapping(
                            site,
                            role["root"],
                            role["frontier"],
                            role["parents"],
                            role["costs"],
                            goal if spec.needs_goal else "",
                            model,
                        ),
                    )
    for role in roles:
        for spec in grid_specifications(role["layout"], role["root_parent"]):
            goals = role["goals"] if spec.needs_goal else [""]
            models = _model_paths(role, spec.model)
            for goal, model in itertools.product(goals, models):
                yield GridExplanation(
                    spec,
                    GridMapping(
                        site,
                        role["root"],
                        role["frontier"],
                        role["parents"],
                        role["costs"],
                        goal,
                        model,
                    ),
                )


def check_partition(development, validation) -> None:
    """Full (count, seed) cases must be disjoint and non-empty."""
    if not development or not validation:
        raise ValueError("Development and validation episodes are both required")
    if set(development) & set(validation):
        raise ValueError("Validation reuses a development episode")


def _readout_fields(part: dict) -> dict:
    """Portable optional readouts. A shared physical chart is stored only once."""
    return {key: part[key] for key in ("return_projection", "grounding") if key in part}


@dataclass(frozen=True)
class FrozenPolicyBank:
    """Everything fixed before validation: banks, choices and held-out episodes."""

    source_digest: str
    domain: dict
    development: tuple[tuple[int, int], ...]
    validation: tuple[tuple[int, int], ...]
    parts: dict
    limits: PolicyLimits
    audit: dict = field(default_factory=dict, compare=False)

    def manifest(self) -> dict:
        """Only fixed experiment choices, excluding the discovery audit."""
        return {
            "schema": BANK_SCHEMA,
            "grammar": GRAMMAR,
            "rrt_grammar": RRT_GRAMMAR,
            "domain": self.domain,
            "source_digest": self.source_digest,
            "development": [list(c) for c in self.development],
            "validation": [list(c) for c in self.validation],
            "weights": [1 / len(self.validation)] * len(self.validation),
            "parts": {
                site: {
                    "status": part["status"],
                    "explanations": [explanation_data(e) for e in part["explanations"]],
                    "selected": part["selected"],
                    "readout": part["readout"],
                    "plan_rules": part.get("plan_rules", []),
                    **_readout_fields(part),
                }
                for site, part in sorted(self.parts.items())
            },
            "limits": asdict(self.limits),
            "probe_rules": {
                "edits_per_run": self.limits.edits_per_run,
                "probed_runs_per_part_per_episode": self.limits.probed_runs,
                "rotation_degrees": 90,
                "rotation_cosine": ROTATION_COSINE,
                "world_shift": WORLD_SHIFT,
                "seeds": "phase:case:call:site:ordinal strings; runs by phase:case:site",
                "run_selection": RUN_SELECTION,
                "loops_without_binding": LOOP_RULES,
                "cross_call": CHAIN_RULES,
            },
            "selection_rule": SELECTION_RULE,
        }

    @property
    def fingerprint(self) -> str:
        """Freeze source, grammar, banks, choices and validation episodes together."""
        return digest(self.manifest())

    def save(self, path: Path) -> None:
        """Persist the manifest before validation executes the policy."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**self.manifest(), "fingerprint": self.fingerprint}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_policy_bank(path: Path) -> FrozenPolicyBank:
    """Reload a bank and verify its integrity hash; nothing is rediscovered."""
    data = json.loads(path.read_text())
    if data.get("schema") != BANK_SCHEMA:
        raise ValueError(
            f"Rediscover this bank: schema {BANK_SCHEMA} also explains sampling "
            "trees (RRT and RRT-Connect) and counts their nodes"
        )
    if data.get("grammar") != GRAMMAR or data.get("rrt_grammar") != RRT_GRAMMAR:
        raise ValueError("Frozen bank uses a different grammar")
    parts = {
        site: {
            "status": part["status"],
            "explanations": [load_explanation(e) for e in part["explanations"]],
            "selected": part["selected"],
            "readout": part["readout"],
            "plan_rules": part["plan_rules"],
            **_readout_fields(part),
        }
        for site, part in data["parts"].items()
    }
    bank = FrozenPolicyBank(
        data["source_digest"],
        data["domain"],
        tuple(tuple(c) for c in data["development"]),
        tuple(tuple(c) for c in data["validation"]),
        parts,
        PolicyLimits(**data["limits"]),
    )
    if bank.fingerprint != data["fingerprint"]:
        raise ValueError("Frozen bank integrity check failed")
    _validate_groundings(parts)
    return bank


def _validate_groundings(parts: dict) -> None:
    """Require the same witness criterion in development and validation."""
    for part in parts.values():
        if "return_projection" in part:
            validate_rule(part["return_projection"])
        if "grounding" in part:
            if part["grounding"].get("protocol") != PROTOCOL:
                raise ValueError(
                    "This frozen bank uses a different Check 2 criterion. "
                    "Rerun discovery without --frozen to bind the task goal and collect action witnesses."
                )
            validate_rule(part["grounding"]["rule"])


def _sample_runs(counts: dict, producers: dict, phase: str, case, limit: int) -> dict:
    """Which runs of each part get paired edits; fixed before any result.

    Runs that may have produced a new stored plan come first; seeded draws fill
    the remaining places (or choose among producers when they exceed the limit).
    """
    chosen = {}
    for site, count in counts.items():
        rng = random.Random(f"{phase}:{case}:{site}:runs")
        first = sorted(producers.get(site, ()))
        if len(first) >= limit:
            chosen[site] = set(rng.sample(first, limit))
            continue
        taken = set(first)
        rest = [i for i in range(count) if i not in taken]
        fill = rng.sample(rest, min(limit - len(first), len(rest)))
        chosen[site] = taken | set(fill)
    return chosen


def _new_plan(old: tuple, new: tuple) -> bool:
    """A call stored a new, non-empty plan rather than consuming the old one."""
    if not new or new == old:
        return False
    consumed = len(new) < len(old) and old[-len(new) :] == new
    return not consumed


def _count_runs(program: PolicyProgram, domain, case) -> tuple[dict, dict, list]:
    """Runs per part, and the runs that may have produced a new stored plan.

    In a call that stores a new non-empty plan, the last run of each part is a
    candidate producer: a later run of the same loop would overwrite the plan.
    Only the policy's ordinary behavior is used, never a probe's result.
    """
    trace = run_episode(program, domain, case, capture=False)
    counts: dict[str, int] = {}
    producers: dict[str, set] = {}
    for call in trace.calls:
        last: dict[str, int] = {}
        for run in call.runs:
            last[run.site] = counts.get(run.site, 0)
            counts[run.site] = last[run.site] + 1
        if any(
            _new_plan(call.plans_before.get(a, ()), call.plans_after.get(a, ()))
            for a in set(call.plans_before) | set(call.plans_after)
        ):
            for site, index in last.items():
                producers.setdefault(site, set()).add(index)
    return counts, producers, [c.action for c in trace.calls]


@dataclass
class GridPlanReadouts:
    """The point functions and cache rules applicable to one candidate invocation."""

    functions: dict
    bindings: dict[PlanRule, Binding | str]
    returned: ReturnedPathOutput | None

    @classmethod
    def bind(cls, part, call, run, after, engine, development) -> "GridPlanReadouts":
        """Use frozen choices on validation and retain the binding for every probe."""
        functions = point_functions(run.capture.callables, after)
        projection = part.get("return_projection") or part.get("grounding", {}).get(
            "rule", {}
        )
        conversion = projection.get("returned_path_readout")
        frozen = (
            None if development else [PlanRule(**r) for r in part.get("plan_rules", ())]
        )
        # A returned-route conversion is bound to its actual producer below.
        # It is a comprehension site, so looking it up as a callable cannot bind it.
        callable_rules = (
            None if frozen is None else [r for r in frozen if r.function != conversion]
        )
        bindings = {}
        for attribute in sorted(call.plans_before.keys() | call.plans_after.keys()):
            points = call.plans_after.get(attribute, ())
            if points != call.plans_before.get(attribute, ()):
                bindings.update(
                    plan_bindings(
                        attribute,
                        points,
                        engine,
                        functions,
                        part["readouts"],
                        frozen=callable_rules,
                    )
                )
        returned = None
        if conversion and engine.reached_goal:
            chart = AffineGrid.from_rule(projection)
            returned = ReturnedPathOutput.match(
                part, call, run, after, engine.path(), chart, conversion, development
            )
            if returned is not None and (frozen is None or returned.rule in frozen):
                functions[conversion] = returned.point
                points = call.plans_after[returned.attribute]
                if points != call.plans_before.get(returned.attribute):
                    # The verified return already supplies both endpoints and the
                    # exact tail. No inverse fit of the stored coordinates is needed.
                    bindings[returned.rule] = Binding(
                        0, returned.cells[-1], points[len(returned.cells) :]
                    )
        return cls(functions, bindings, returned)

    def freeze(self, part, selected) -> None:
        """Keep selected plan rules and any directly witnessed output of a survivor."""
        templates = list(self.bindings) if selected else []
        if self.returned is not None:
            templates.append(self.returned.rule)
            name = self.returned.rule.function
            if name not in part["readouts"]:
                part["readouts"].append(name)
        for template in templates:
            template.freeze(part)


class EpisodeAnalyzer:
    """Online, per-call analysis; each call's frames are released afterwards.

    `parts[site]` holds the explanations to check, an optional preselected identifier,
    and the read-out names to try when linking plans.
    """

    def __init__(
        self, program, domain, parts: dict, case, phase: str, limits, grounding=None
    ) -> None:
        self.grounding = grounding
        self.program, self.domain, self.parts = program, domain, parts
        self.case, self.phase, self.limits = case, phase, limits
        self.sampled: dict[str, set] = {}
        self.part_index: dict[str, int] = {}
        self.runs: list[dict] = []
        self.calls: list[dict] = []
        self.versions: dict[str, dict] = {}
        self.history: list[dict] = []
        self.actions: list = []
        self.executions: dict = {}
        self.replays: list = []
        self.ignored: dict[str, frozenset] = {}

    def __call__(self, call: CallRecord, policy, state, extra, after) -> None:
        self.actions.append(call.action)
        if self.phase == "development":
            # Point arrays the policy holds are read-out candidates, like callables.
            arrays = sorted(point_functions({}, after))
            for part in self.parts.values():
                if part["status"] not in SEARCH_PARTS:
                    continue
                names = part["readouts"]
                names.extend(n for n in arrays if n not in names)
        # Replays stop when a recognised search runs again. An unknown loop does
        # not stop them: if it replaces the cache, the replay's cache check stops
        # it, and the plan-only and restoration controls test mediation anyway.
        search_sites = {s for s, p in self.parts.items() if p["status"] in SEARCH_PARTS}
        for replay in self.replays:
            replay.step(self.program, self.domain, call, state, extra, search_sites)
        self.replays = [r for r in self.replays if r.evidence["status"] == "pending"]
        trees, sampled_trees = [], []
        statuses = set()
        unexplained = False
        for run in call.runs:
            entry, tree, readouts = self._run(call, run, (policy, state, extra), after)
            entry["index"] = len(self.runs)
            self.runs.append(entry)
            statuses.add(entry["part_status"])
            # A loop that may be a search but is not explained could have made
            # any plan this call stores.
            unexplained |= (
                entry["status"] != "supported"
                and entry["part_status"] != "not_search_shaped"
            )
            if isinstance(tree, GridSearch):
                assert readouts is not None
                trees.append((entry, tree, readouts))
            elif tree is not None:
                sampled_trees.append((entry, tree))
        self._versions(call, trees, after, unexplained, sampled_trees)
        if call.method == "get_action":
            self.calls.append(self._classify(call, (policy, state, extra), statuses))
        # Release frames only now: probes of a later run replay the earlier ones.
        for run in call.runs:
            run.capture.release()
        self.executions.clear()

    def _run(
        self, call, run, before, after
    ) -> tuple[dict, object, GridPlanReadouts | None]:
        index = self.part_index.get(run.site, 0)
        self.part_index[run.site] = index + 1
        part = self.parts.get(run.site)
        entry: dict = {
            "call": call.index,
            "method": call.method,
            "methods": list(run.methods),
            "site": run.site,
            "ordinal": run.ordinal,
            "visits": run.visits,
            "part_status": part["status"] if part else "unseen_part",
            "explanations": {},
            "probed": False,
        }
        if not part or part["status"] != "search":
            shaped = part is not None and part["status"] == "not_search_shaped"
            if shaped:
                # The frozen "not a search" verdict is re-checked on this run.
                if run.site not in self.ignored:
                    self.ignored[run.site] = ignored_names(
                        self.program, run.site, self.parts
                    )
                signature = worklist_signature(
                    run,
                    ignore=self.ignored[run.site],
                    read=_read_names(self.program, run.site),
                    iterated=self.program.sites[run.site].get("iterates"),
                )
                reason = unreadable_reason(signature)
                if reason:
                    entry.update(
                        part_status=UNREADABLE, unreadable=reason, worklist=signature
                    )
                    shaped = False
            entry["status"] = "not_search_shaped" if shaped else "unresolved"
            return entry, None, None
        engines = {}
        for explanation in part["explanations"]:
            result, engine = compare(explanation, run)
            entry["explanations"][explanation.identifier] = result
            if engine is not None:
                engines[explanation.identifier] = (explanation, engine)
        development = self.phase == "development"
        readouts = {
            i: GridPlanReadouts.bind(part, call, run, after, engine, development)
            for i, (_, engine) in engines.items()
            if isinstance(engine, GridSearch)
        }
        if index in self.sampled.get(run.site, ()):
            entry["probed"] = True
            if sampling(part):
                self._probe_tree(call, run, before, entry, engines)
            else:
                self._probe(call, run, before, entry, engines, readouts)
        survivors = {
            i: pair
            for i, pair in engines.items()
            if entry["explanations"][i]["status"] == "supported"
        }
        selected = part["selected"] or next(iter(survivors), None)
        if development:
            for identifier, bound in readouts.items():
                if identifier in survivors:
                    bound.freeze(part, identifier == selected)
        if survivors and "grounding" in part:
            assert self.grounding is not None
            binding = part["grounding"]
            mapping = waypoint_mapping(part, run, call)
            if mapping is not None:
                entry["waypoint_mapping"] = mapping
            results = self.grounding.check(
                binding["rule"],
                survivors,
                start_trees=binding.get("start_trees"),
                development=self.phase == "development",
                defer_witnesses=True,
                site=run.site,
                call_index=call.index,
                model_points=run.capture.model_points,
            )
            for identifier, evidence in results.items():
                entry["explanations"][identifier]["environment"] = evidence
        chosen = entry["explanations"].get(selected) if selected else None
        entry["selected"] = selected
        if chosen is None:
            entry["status"] = "unresolved"
        elif chosen["status"] != "supported":
            entry["status"] = "rejected"
        else:
            entry.update(
                status="supported",
                features=chosen["features"],
                reached_goal=chosen["reached_goal"],
            )
            return entry, engines[selected][1], readouts.get(selected)
        return entry, None, None

    def _probe(self, call, run, before, entry, engines, readouts) -> None:
        seed = f"{self.phase}:{self.case}:{call.index}:{run.site}:{run.ordinal}"
        executed: dict = {}
        for identifier, (explanation, engine) in engines.items():
            result = entry["explanations"][identifier]
            records = []
            runtime = []
            edits = choose_edits(
                explanation,
                run,
                seed,
                self.limits.edits_per_run,
                guard_margins=self.program.sites[run.site].get("guard_margins", ()),
            )
            bound = readouts[identifier]
            for edit in detour_edits(explanation, run, engine, bound.bindings.values()):
                if edit not in edits:
                    edits.append(edit)
            for edit in edits:
                if edit not in executed:
                    executed[edit] = execute_edit(
                        self.program, call, before, edit, self.domain
                    )
                record = check_edit(explanation, executed[edit], edit, engine.result())
                records.append(record)
                runtime.append((edit, executed[edit], record))
            self.executions[(run.site, run.ordinal, identifier)] = runtime
            result["probes"] = records
            failed = [r for r in records if not r["passed"]]
            if failed:
                result.update(
                    status="rejected", reason="intervention", counterexample=failed[0]
                )

    def _probe_tree(self, call, run, before, entry, engines) -> None:
        """Sampling trees: move a node (on a stored plan's path, and one seeded
        node); the edited run must follow the engine moved the same way."""
        seed = f"{self.phase}:{self.case}:{call.index}:{run.site}:{run.ordinal}"
        executed: dict = {}
        plans = {
            a: v
            for a, v in call.plans_after.items()
            if v and v != call.plans_before.get(a)
        }
        for identifier, (explanation, engine) in engines.items():
            result = entry["explanations"][identifier]
            records, runtime = [], []
            for edit in tree_detours(explanation, run, engine, plans, seed):
                if edit not in executed:
                    executed[edit] = execute_edit(
                        self.program, call, before, edit, self.domain
                    )
                record = check_tree_edit(explanation, executed[edit], edit)
                records.append(record)
                runtime.append((edit, executed[edit], record))
            self.executions[(run.site, run.ordinal, identifier)] = runtime
            result["probes"] = records
            failed = [r for r in records if not r["passed"]]
            if failed:
                result.update(
                    status="rejected", reason="intervention", counterexample=failed[0]
                )

    def _versions(
        self, call: CallRecord, trees: list, after, unexplained, sampled=()
    ) -> None:
        """A plan version starts when a call replaces (not merely consumes) a plan."""
        for attribute in sorted(set(call.plans_before) | set(call.plans_after)):
            old = call.plans_before.get(attribute, ())
            new = call.plans_after.get(attribute, ())
            if old == new:
                continue
            links: dict[str, int] = {}
            producer = None
            for entry, tree, bound in trees:
                output = bound.returned
                for name in self.parts[entry["site"]]["readouts"]:
                    if name not in bound.functions:
                        continue
                    if output is not None and name == output.rule.function:
                        linked = attribute == output.attribute
                    elif tree.spec.layout == "paths":
                        linked = any(
                            rule.attribute == attribute
                            and rule.function == name
                            and isinstance(binding, Binding)
                            for rule, binding in bound.bindings.items()
                        )
                    else:
                        linked = link_plan(new, tree.parents, bound.functions[name])
                    if linked:
                        links.setdefault(name, entry["index"])
                        producer = entry["index"]
            for entry, engine in sampled:
                if on_tree_path(new, engine) is not None:
                    links.setdefault(TREE_READOUT, entry["index"])
                    producer = entry["index"]
            consumed = bool(new) and len(new) < len(old) and old[-len(new) :] == new
            if producer is None and consumed:
                continue
            # A plan no search in this call produced that is identical to another
            # plan the policy already holds (`self.path = self.delivery`) is a
            # copy: it carries that plan's provenance, not "no source".
            copied_from = None
            if producer is None and new:
                for other, points in sorted(call.plans_after.items()):
                    if other != attribute and points == new and other in self.versions:
                        copied_from = self.versions[other]["index"]
                        break
            version: dict = {
                "attribute": attribute,
                "call": call.index,
                "waypoints": len(new),
                "producer": producer,
                "links": links,
                "consumers": 0,
                "world_insensitive": 0,
                "chains": [],
                "causal_status": "unresolved",
                "unexplained_loop_in_call": unexplained,
                # A sampling tree ran but no tree read-out reads this plan.
                "unlinked_search_in_call": bool(sampled) and producer is None,
                "copied_from": copied_from,
            }
            for entry, engine, bound in trees:
                part = self.parts[entry["site"]]
                explanation = next(
                    e for e in part["explanations"] if e.identifier == entry["selected"]
                )
                runtime = self.executions.get(
                    (entry["site"], entry["ordinal"], entry["selected"]), []
                )
                for rule, binding in bound.bindings.items():
                    if rule.attribute != attribute:
                        continue
                    output = bound.returned
                    chain, replays = check_plan_chain(
                        rule,
                        binding,
                        new,
                        engine,
                        bound.functions.get(rule.function),
                        explanation,
                        runtime,
                        after,
                        returned=(
                            output
                            if output is not None and rule == output.rule
                            else None
                        ),
                    )
                    chain["producer"] = entry["index"]
                    version["chains"].append(chain)
                    self.replays.extend(replays)
            self._tree_chains(version, attribute, new, sampled, after)
            version["index"] = len(self.history)
            self.history.append(version)
            self.versions[attribute] = version

    def _tree_chains(self, version, attribute, new, sampled, after) -> None:
        """Tree read-outs are proposed on development plans only, then frozen."""
        for entry, engine in sampled:
            part = self.parts[entry["site"]]
            rule = {"attribute": attribute, "readout": TREE_READOUT}
            rules = part.setdefault("plan_rules", [])
            if self.phase == "development" and rule not in rules:
                if on_tree_path(new, engine) is not None:
                    rules.append(rule)
            explanation = next(
                e for e in part["explanations"] if e.identifier == entry["selected"]
            )
            runtime = self.executions.get(
                (entry["site"], entry["ordinal"], entry["selected"]), []
            )
            if rule in rules:
                chain, replays = check_tree_chain(
                    rule, new, engine, explanation, runtime, after
                )
                chain["producer"] = entry["index"]
                version["chains"].append(chain)
                self.replays.extend(replays)

    def _classify(self, call: CallRecord, before, statuses: set) -> dict:
        record: dict = {"call": call.index, "probes": []}
        if statuses & set(SEARCH_PARTS):
            record["category"] = "ran_search"
            return record
        # A loop not known to be a search (or not): it may drive this action, so
        # the call is not "neither". It does not hide plan evidence, though.
        unknown = bool(statuses - {"not_search_shaped"})
        record["unknown_loop"] = unknown
        category = "neither"
        for attribute, points in sorted(call.plans_before.items()):
            if not points:
                continue
            probe = follow_probe(self.program, self.domain, call, before, attribute)
            version = self.versions.get(attribute)
            # Structural tree-shape match only; never causal evidence by itself.
            probe["linked"] = bool(version and version["producer"] is not None)
            probe["version"] = version["index"] if version else None
            record["probes"].append(probe)
            if not probe["passed"] or version is None:
                continue
            if unknown and version["call"] >= call.index:
                # The unknown loop may have replaced this plan during the call.
                probe["stored_this_call"] = True
                continue
            version["consumers"] += 1
            version["world_insensitive"] += bool(probe.get("world_insensitive"))
            # Provisional: the evidence category is known once replays finish.
            category = "followed_plan"
        if category == "neither" and unknown:
            category = "unresolved_loop"
        record["category"] = category
        return record


def analyze_episode(
    program: PolicyProgram, domain, parts: dict, case, phase: str, limits
) -> dict:
    """Plain run, a counting run, then one replay with every check and probe."""
    grounding = (
        EpisodeGrounding(domain)
        if any("grounding" in p for p in parts.values())
        else None
    )
    needs_trials = any(
        p["grounding"]["rule"]["kind"] != "unavailable"
        for p in parts.values()
        if "grounding" in p and p["status"] == "search"
    )
    plain = run_episode(
        program,
        domain,
        case,
        instrumented=False,
    )
    counts, producers, counted = _count_runs(program, domain, case)
    analyzer = EpisodeAnalyzer(program, domain, parts, case, phase, limits, grounding)
    analyzer.sampled = _sample_runs(counts, producers, phase, case, limits.probed_runs)
    full = run_episode(
        program,
        domain,
        case,
        after_call=analyzer,
        after_state=grounding.observe if grounding and needs_trials else None,
        before_call=grounding.capture_input if grounding and needs_trials else None,
    )
    actions = [c.action for c in plain.calls]
    if actions != counted or actions != analyzer.actions:
        raise AssertionError("Observation changed the policy's actions")
    if grounding:
        grounding.finish_witnesses(case, parts)
    finish_chains(analyzer.history)
    # Rotation identifies cache consumers; the followed version's chain evidence
    # says whether that cache is known to come from search.
    for call in analyzer.calls:
        if call["category"] == "followed_plan":
            _resolve_followed(call, analyzer.history)
    _attribute_use(analyzer.runs, analyzer.history)
    return {
        "case": list(case),
        "solved": full.solved,
        "steps": full.steps,
        "runs": analyzer.runs,
        "calls": analyzer.calls,
        "versions": analyzer.history,
        "run_counts": counts,
        **({"environment_trials": grounding.manifest()} if grounding else {}),
    }


def _resolve_followed(call: dict, versions: list[dict]) -> None:
    """A plan-following call takes the strongest evidence among followed versions."""
    followed = [p for p in call["probes"] if p["passed"] and p["version"] is not None]
    statuses = {versions[p["version"]]["causal_status"] for p in followed}
    status = next(s for s in FOLLOWED if s in statuses)
    call["category"] = FOLLOWED[status]
    if status == "supported":
        call["world_insensitive"] = any(
            p.get("world_insensitive")
            for p in followed
            if versions[p["version"]]["causal_status"] == "supported"
        )


def _attribute_use(runs: list[dict], versions: list[dict]) -> None:
    """How each supported run's result reached behavior, if it did."""
    followed = {
        c["producer"]
        for v in versions
        for c in v["chains"]
        if c["status"] == "supported"
    }
    for run in runs:
        if run["status"] != "supported":
            continue
        probes = (run["explanations"].get(run["selected"]) or {}).get("probes", [])
        if run["index"] in followed:
            run["use"] = "plan_followed"
        elif any(p.get("observed_action_changed") for p in probes):
            run["use"] = "edit_changed_action"
        elif any(p.get("observed_plans_changed") for p in probes):
            run["use"] = "edit_changed_plan"
        elif run["probed"]:
            run["use"] = "no_use_found"
        else:
            run["use"] = "untested"


def _mean(values: list[dict], key: str) -> float | None:
    if not values or any(v.get(key) is None for v in values):
        return None
    return sum(float(v[key]) for v in values) / len(values)


def account(episode: dict, frozen_parts: dict | None = None) -> dict:
    """Per-part tables plus the program row, combined by what each number means."""
    parts: dict[str, dict] = {}
    for run in episode["runs"]:
        row = parts.get(run["site"])
        if run["part_status"] == "not_search_shaped":
            if row is None:
                row = parts[run["site"]] = {"runs": 0, "status": "not_search_shaped"}
            row["runs"] += 1
            continue
        if row is None or "supported" not in row:
            # A "not a search" part can have runs re-checked as unreadable in
            # validation; its row then counts every run, with the unknown ones
            # under unresolved_or_rejected.
            row = parts[run["site"]] = {
                "runs": row["runs"] if row else 0,
                "status": run["part_status"],
                "supported": 0,
                "unresolved_or_rejected": 0,
                "initialization_runs": 0,
                **{k: 0 for k in EFFORT},
                **{k: 0 for k in DEPTH},
                "attributed_expansion_events": 0,
                "plan_versions_linked": 0,
            }
        row["runs"] += 1
        row["initialization_runs"] += run["call"] == 0
        if run["status"] != "supported":
            row["unresolved_or_rejected"] += 1
            continue
        row["supported"] += 1
        for key in EFFORT:
            row[key] += run["features"][key]
        for key in DEPTH:
            row[key] = max(row[key], run["features"][key])
        if run["use"] in ("plan_followed", "edit_changed_action"):
            row["attributed_expansion_events"] += run["features"]["expansion_events"]
        row["plan_versions_linked"] += len(
            [v for v in episode["versions"] if v["producer"] == run["index"]]
        )
    search_runs = [
        r for r in episode["runs"] if r["part_status"] != "not_search_shaped"
    ]
    complete = all(r["status"] == "supported" for r in search_runs)
    supported = [r for r in search_runs if r["status"] == "supported"]
    found, stuck, stuck_calls = decisions(search_runs, frozen_parts)
    calls = episode["calls"]
    categories = {
        name: sum(c["category"] == name for c in calls) for name in CALL_CATEGORIES
    }
    followed = [c for c in calls if c["category"] == "followed_witnessed_plan"]
    # The share's max adds calls whose plan evidence is unresolved and calls that
    # ran a loop never classified in development. Disproved and unmatched plans
    # are excluded from both ends.
    possible = (
        categories["followed_witnessed_plan"]
        + categories["followed_unresolved_plan"]
        + categories["unresolved_loop"]
    )
    program = {
        "complete": complete,
        # What M counts: grid squares, or nodes added to sampling trees.
        "units": sorted({r["features"].get("unit", "square") for r in supported}),
        "search_runs": len(search_runs),
        "supported_runs": len(supported),
        "planning_events": sum(
            r["features"]["expansion_events"] > 0 for r in supported
        ),
        **{k: sum(r["features"][k] for r in supported) for k in EFFORT},
        **{k: max((r["features"][k] for r in supported), default=0) for k in DEPTH},
        "initialization_runs": sum(r["call"] == 0 for r in search_runs),
        "initialization_expansion_events": sum(
            r["features"]["expansion_events"] for r in supported if r["call"] == 0
        ),
        "attributed_expansion_events": sum(
            r["features"]["expansion_events"]
            for r in supported
            if r["use"] in ("plan_followed", "edit_changed_action")
        ),
        "runs_with_untested_use": sum(r["use"] == "untested" for r in supported),
        "runs_without_action_witness": sum(
            r["use"] not in ("plan_followed", "edit_changed_action") for r in supported
        ),
        "action_calls": len(calls),
        **categories,
        "followed_plan_share": (
            categories["followed_witnessed_plan"] / len(calls) if calls else None
        ),
        "followed_plan_share_max": possible / len(calls) if calls else None,
        "searched_share": categories["ran_search"] / len(calls) if calls else None,
        "world_insensitive_share": (
            sum(bool(c.get("world_insensitive")) for c in followed) / len(followed)
            if followed
            else None
        ),
        "non_search_loop_runs": len(episode["runs"]) - len(search_runs),
        # Every call counts: the reset call plus each action call.
        "calls": len(calls) + 1,
        "searching_decisions": len(found),
        "planning_rate": len(found) / (len(calls) + 1),
        "stuck_searches": stuck,
        "stuck_calls": stuck_calls,
        "decisions": found,
        **decision_spreads(found),
        # The method's per-call score: planning rate x mean squares per decision.
        "prev_planning_score": sum(d["squares"] for d in found) / (len(calls) + 1),
    }
    if not complete:
        # An unresolved run is not zero; withhold totals rather than undercount.
        for key in WITHHELD:
            program[f"explained_only_{key}"] = program[key]
            program[key] = None
        program["explained_only_stuck_searches"] = stuck
        program["stuck_searches"] = None
        # An unknown run could take an otherwise stuck call beyond the root.
        program["stuck_calls"] = None
    return {"parts": parts, "program": program}


def known_part(row: dict, key: str):
    """A total, or if it is withheld, its explained part (a lower bound)."""
    value = row.get(key)
    return row.get(f"explained_only_{key}") if value is None else value


def summarize(episodes: list[dict]) -> dict:
    """Uniform means over validation episodes; withheld if any episode is."""
    rows = [e["accounting"]["program"] for e in episodes]
    bounds = [{k: known_part(r, k) for k in WITHHELD} for r in rows]
    keys = (
        "calls",
        "searching_decisions",
        "planning_rate",
        "stuck_searches",
        "prev_planning_score",
        "planning_events",
        *EFFORT,
        "attributed_expansion_events",
        "runs_with_untested_use",
        "runs_without_action_witness",
        "initialization_expansion_events",
        "action_calls",
        "followed_plan_share",
        "followed_plan_share_max",
        "searched_share",
    )
    return {
        "episodes": len(rows),
        "complete": all(r["complete"] for r in rows),
        "units": sorted({u for r in rows for u in r.get("units", ())}),
        "mean": {k: _mean(rows, k) for k in keys},
        "max": {
            k: (
                None
                if any(r[k] is None for r in rows)
                else max((r[k] for r in rows), default=0)
            )
            for k in DEPTH
        },
        # Means and maxima of known parts: lower bounds where totals are withheld.
        "lower_bound": {
            k: (
                _mean(bounds, k)
                if k not in DEPTH
                else (
                    None
                    if any(b[k] is None for b in bounds)
                    else max((b[k] for b in bounds), default=0)
                )
            )
            for k in WITHHELD
        },
        # Every searching decision of every episode counts once.
        "pooled": {
            "searching_decisions": sum(len(r["decisions"]) for r in rows),
            **decision_spreads([d for r in rows for d in r["decisions"]]),
        },
        "solved": sum(e["solved"] for e in episodes),
    }


def _best(scores: dict) -> str:
    """The highest score; the identifier or name breaks ties."""
    return min(scores, key=lambda key: (-scores[key], key))


def _first_best(scores: dict) -> str:
    """The highest score; the earliest entry breaks ties."""
    return max(scores, key=lambda key: scores[key])


def _bank_parts(bank_parts: dict) -> dict:
    """Validation view: frozen explanations, preselection and one read-out."""
    return {
        site: {
            "status": part["status"],
            "explanations": part["explanations"],
            "selected": part["selected"],
            "readouts": [part["readout"]] if part["readout"] else [],
            "plan_rules": part.get("plan_rules", []),
            **_readout_fields(part),
        }
        for site, part in bank_parts.items()
    }


def _discover_sampling(
    site: str, runs: list[RunRecord], limits, audit: dict, record: dict
) -> dict | None:
    """Explain a loop as a sampling tree (RRT) if it draws random numbers and
    its values have tree shapes.

    None when no pass drew random numbers (growing a tree from fixed offsets is
    not sampling), or there is no tree binding or no step heading for a visible
    aim to fit ingredients from: the loop then gets the hidden-worklist checks
    like any other unbound loop. A loop with tree shapes and aimed steps that
    no explanation fits (none tested, or none supported) is unknown, never
    zero.
    """
    record["random_passes"] = sum(run.capture.random_passes for run in runs)
    if not record["random_passes"]:
        return None
    roles = rrt_bindings(runs)
    record["rrt_bindings"] = len(roles)
    if not roles:
        return None
    found: list[tuple] = []
    tested, untested, mostly = 0, 0, 0
    notes: dict = {}
    for explanation in rrt_proposals(site, roles, runs, notes):
        if audit["tested"] >= limits.candidates:
            audit["candidate_budget"] = True
            break
        audit["tested"] += 1
        tested += 1
        results = [compare_rrt(explanation, run)[0] for run in runs]
        if not all(r["status"] == "supported" for r in results):
            continue
        # A target that is never out of reach leaves the step limit untested
        # (as when the "target" is the new node itself): not an explanation.
        if not any(r["features"]["truncated_steps"] for r in results):
            untested += 1
            continue
        if mostly_read(explanation, results):
            mostly += 1
            continue
        found.append((explanation, results))
    survivors = fewest_read(found)
    record.update(
        tested=record["tested"] + tested,
        ordinary_survivors=len(survivors),
        rrt_step_limit_untested=untested,
        rrt_mostly_shortened=mostly,
        rrt_aimed_steps=notes.get("aimed", 0),
    )
    if not tested and not notes.get("aimed"):
        return None
    return {
        "status": "search" if survivors else "no_explanation",
        "explanations": survivors,
        "selected": None,
        "readouts": [],
    }


def _ordinary_grid(
    explanation: GridExplanation, runs: list[RunRecord], limits: PolicyLimits
) -> tuple[bool, list[str | int]]:
    """Test every ordinary run, proposing bounds only from witnessed cutoffs."""
    can_refine = explanation.depth_limit is None and explanation.spec.unit_depths
    bounds: set[int] = set()
    common_inputs: set[str] | None = None
    for run in runs:
        result, _ = compare_run(explanation, run, propose_cutoff=can_refine)
        if result["status"] == "supported":
            continue
        if "possible_depth_limit" not in result:
            return False, []
        bound = result["possible_depth_limit"]
        bounds.add(bound)
        _, entry = next(run.capture.frames())
        values, _ = inventory(entry, limits.mapping_depth, limits.selectors)
        inputs = {path for path, v in values.items() if type(v) is int and v == bound}
        common_inputs = inputs if common_inputs is None else common_inputs & inputs
    if not bounds:
        return True, []
    choices: list[str | int] = sorted(common_inputs or ())
    if len(bounds) == 1:
        choices.extend(bounds)
    return False, choices


def _grid_survivors(
    explanations: Iterator[GridExplanation],
    runs: list[RunRecord],
    limits: PolicyLimits,
    audit: dict,
    record: dict,
) -> list[GridExplanation]:
    survivors: list[GridExplanation] = []
    guard = runs[0].selection_guard
    cutoffs = []
    if guard is not None:
        # A nonempty worklist stopped at the source's counter guard. Freeze
        # its input selector; the bound may differ on each new invocation.
        for run in runs:
            if (
                run.selection_guard != guard
                or run.selection_limit is None
                or not run.stable_limit
            ):
                guard = None
                break
            kind, last = deque(run.capture.frames(), maxlen=1)[0]
            if kind == "exit" and last.get(guard.counter) == run.selection_limit:
                cutoffs.append(last)

    def bounded_frontier(path: str) -> bool:
        for frame in cutoffs:
            try:
                work = select(frame, path)
            except (KeyError, TypeError, IndexError, ValueError):
                continue
            if type(work) in (list, deque) and work:
                return True
        return False

    for base in explanations:
        if guard and bounded_frontier(base.mapping.frontier):
            base = replace(base, selection_guard=guard)
        if (
            base.spec.fields
            or base.spec.layout == "paths"
            or runs[0].scans_tables(base.mapping.parents, base.mapping.costs)
        ):
            base = replace(base, verify_work=True)
        pending = [base]
        matched_input = False
        while pending:
            candidate = pending.pop()
            # Prefer a verified per-run input to a duplicate fixed literal.
            if matched_input and type(candidate.depth_limit) is int:
                continue
            if audit["tested"] >= limits.candidates:
                audit["candidate_budget"] = True
                return survivors
            audit["tested"] += 1
            record["tested"] += 1
            accepted, bounds = _ordinary_grid(candidate, runs, limits)
            if accepted:
                survivors.append(candidate)
                matched_input = matched_input or isinstance(candidate.depth_limit, str)
            else:
                pending.extend(replace(base, depth_limit=b) for b in reversed(bounds))
    return survivors


def discover_policy(
    program: PolicyProgram,
    domain,
    development,
    validation,
    limits: PolicyLimits = PolicyLimits(),
    *,
    groundings: dict[str, dict] | None = None,
) -> FrozenPolicyBank:
    """Bank every part on development episodes; held-out episodes stay unexecuted."""
    development, validation = tuple(development), tuple(validation)
    check_partition(development, validation)
    traces, inputs = development_traces(
        program, domain, development, probe_inputs=groundings != {}
    )
    runs: dict[str, list[RunRecord]] = {}
    for trace in traces.values():
        for call in trace.calls:
            for run in call.runs:
                runs.setdefault(run.site, []).append(run)
    audit: dict = {"parts": {}, "tested": 0, "candidate_budget": False}
    parts: dict[str, dict] = {}
    unbound = []
    for site in sorted(program.sites):
        if site not in runs:
            parts[site] = {"status": "not_executed_in_development", "explanations": []}
            continue
        kind = program.sites[site]["kind"]
        if kind == "library":
            # A library graph search runs outside the policy's own code.
            audit["parts"][site] = {"runs": len(runs[site]), "unreadable": LIBRARY}
            parts[site] = {"status": UNREADABLE, "explanations": []}
            continue
        if kind == "recursion":
            # The grammar reads loops; a recursive function only gets the
            # worklist test, on its calls' arguments.
            audit["parts"][site] = {"runs": len(runs[site])}
            unbound.append(site)
            parts[site] = {"status": "not_search_shaped", "explanations": []}
            continue
        roles, bound = grid_bindings(runs[site], limits)
        record = {"runs": len(runs[site]), "bindings": len(roles), **bound, "tested": 0}
        audit["parts"][site] = record
        if not roles:
            found = _discover_sampling(site, runs[site], limits, audit, record)
            if found is not None:
                parts[site] = found
                continue
            unbound.append(site)
            parts[site] = {"status": "not_search_shaped", "explanations": []}
            continue
        # Numbers for the fixed algorithm, proposed from development runs only.
        fits = [fit_role(role, runs[site]) for role in roles]
        record["fitted"] = [
            {
                "moves": fit["moves"],
                "heuristics": fit["heuristics"],
                "fields": fit["fields"],
                "observed_edges": fit["observed_edges"],
                "observed_entries": fit["observed_entries"],
            }
            for fit in fits
        ]
        survivors = _grid_survivors(
            proposals(site, roles, fits, program.sites[site].get("guard_margins", ())),
            runs[site],
            limits,
            audit,
            record,
        )
        record["ordinary_survivors"] = len(survivors)
        readouts = sorted({name for role in roles for name in role["readouts"]})
        parts[site] = {
            "status": "search" if survivors else "no_explanation",
            "explanations": survivors,
            "selected": None,
            "readouts": readouts,
        }
    # Loops without a binding are scanned once every bound part is known.
    for site in unbound:
        signature = scan_runs(
            runs[site],
            ignored_names(program, site, parts),
            _read_names(program, site),
            program.sites[site].get("iterates"),
        )
        reason = unreadable_reason(signature)
        audit["parts"][site].update(worklist=signature, unreadable=reason)
        parts[site]["status"] = UNREADABLE if reason else "not_search_shaped"
    projections = {
        site: returned_path_rule(runs[site])
        for site, part in parts.items()
        if part["status"] == "search"
        and isinstance(part["explanations"][0], GridExplanation)
    }
    groundings = site_groundings(
        program, domain, parts, runs, groundings, projections, inputs
    )
    for site, projection in projections.items():
        # Attribution can use the observed conversion even with Check 2 disabled
        # or with a different physical interpretation supplied by the domain.
        if (
            "returned_path_readout" in projection
            and "returned_path_readout" not in groundings.get(site, {})
        ):
            parts[site]["return_projection"] = projection
    del traces, runs, inputs
    for site, rule in groundings.items():
        grounding = {"protocol": PROTOCOL, "rule": rule}
        if rule["kind"] in RRT_RULES and any(
            isinstance(e, RrtExplanation) and e.spec.trees == 2
            for e in parts[site].get("explanations", ())
        ):
            grounding["start_trees"] = {}
        parts[site]["grounding"] = grounding
    # Paired edits, grounding and plan links on development.
    analyses = [
        analyze_episode(program, domain, parts, case, "development", limits)
        for case in development
    ]
    for site, part in parts.items():
        if part["status"] != "search":
            part.setdefault("selected", None)
            part["readout"] = ""
            if "grounding" in part:
                part["grounding"].update(
                    development=grounding_summary(analyses, site, []), selected=None
                )
            continue
        site_runs = [r for a in analyses for r in a["runs"] if r["site"] == site]
        bank, means = [], {}
        for explanation in part["explanations"]:
            identifier = explanation.identifier
            results = [r["explanations"][identifier] for r in site_runs]
            if all(r["status"] == "supported" for r in results):
                bank.append(explanation)
                means[identifier] = sum(r["features"]["M"] for r in results) / len(
                    results
                )
        audit["parts"][site]["bank"] = len(bank)
        part["explanations"] = bank
        part["status"] = "search" if bank else "no_explanation"
        # Sampling trees' banked explanations differ only in how a weight is
        # written; ties go to the earlier proposal (the code's usual form),
        # not to an identifier that changes with the spec's fields.
        pick = _first_best if sampling(part) else _best
        part["selected"] = pick(means) if means else None
        if "grounding" in part:
            if "start_trees" in part["grounding"]:
                part["grounding"]["start_trees"] = {
                    i: side
                    for i, side in part["grounding"]["start_trees"].items()
                    if i in means
                }
            dev = grounding_summary(analyses, site, means)
            grounded = {
                i: score
                for i, score in means.items()
                if dev["candidates"][i]["combined"] == "supported"
            }
            part["grounding"].update(
                development=dev, selected=pick(grounded) if grounded else None
            )
        counts = {
            name: sum(
                name in v["links"]
                for a in analyses
                for v in a["versions"]
                if v["producer"] is not None
                and a["runs"][v["producer"]]["site"] == site
            )
            for name in part["readouts"]
        }
        audit["parts"][site]["readout_links"] = counts
        best = _best(counts) if counts else ""
        part["readout"] = best if best and counts[best] else ""
        if sampling(part) and part.get("plan_rules"):
            part["readout"] = TREE_READOUT
    frozen = {
        site: {
            "status": p["status"],
            "explanations": p["explanations"],
            "selected": p.get("selected"),
            "readout": p.get("readout", ""),
            "plan_rules": p.get("plan_rules", []),
            **_readout_fields(p),
        }
        for site, p in parts.items()
    }
    audit["development"] = []
    for analysis in analyses:
        episode = {"case": analysis["case"], "accounting": account(analysis, frozen)}
        if groundings:
            episode["environment_trials"] = analysis["environment_trials"]
            episode["grounding_runs"] = [
                {
                    "site": r["site"],
                    "call": r["call"],
                    "ordinal": r["ordinal"],
                    "evidence": {
                        i: v["environment"]
                        for i, v in r["explanations"].items()
                        if "environment" in v
                    },
                }
                for r in analysis["runs"]
                if r["site"] in groundings
            ]
        audit["development"].append(episode)
    return FrozenPolicyBank(
        program.digest,
        grounding_domain(domain),
        development,
        validation,
        frozen,
        limits,
        audit,
    )


def validate_policy(program: PolicyProgram, domain, bank: FrozenPolicyBank) -> dict:
    """Fresh episodes under the frozen bank; nothing is refitted or reselected."""
    if program.digest != bank.source_digest:
        raise ValueError("Frozen bank belongs to a different source")
    _validate_groundings(bank.parts)
    if (
        any("grounding" in p for p in bank.parts.values())
        and grounding_domain(domain) != bank.domain
    ):
        raise ValueError("Frozen grounding belongs to a different physical domain")
    parts = _bank_parts(bank.parts)
    episodes = []
    for case in bank.validation:
        episode = analyze_episode(
            program, domain, parts, case, "validation", bank.limits
        )
        episode["accounting"] = account(episode, bank.parts)
        episodes.append(episode)
    statuses = {}
    for site, part in bank.parts.items():
        if part["status"] != "search":
            continue
        runs = [r for e in episodes for r in e["runs"] if r["site"] == site]
        statuses[site] = {
            e.identifier: (
                "not_executed"
                if not runs
                else (
                    "supported"
                    if all(
                        r["explanations"][e.identifier]["status"] == "supported"
                        for r in runs
                    )
                    else "rejected"
                )
            )
            for e in part["explanations"]
        }
    return {
        "fingerprint": bank.fingerprint,
        "episodes": episodes,
        "bank_validation": statuses,
        "grounding_validation": {
            site: grounding_summary(
                episodes,
                site,
                [e.identifier for e in part["explanations"]],
                part["grounding"]["development"]["candidates"],
            )
            for site, part in bank.parts.items()
            if "grounding" in part
        },
        "summary": summarize(episodes),
    }
