"""Checkpoint every loop and method of a class-based policy across an episode.

It accepts a whole module (imports, helpers, closures, NumPy), because agent-written
policies are classes with state across calls. It is trusted-code instrumentation, not a
sandbox. Names are never interpreted: every `while` loop, outermost `for` loop and
self-recursive function is a part, and its runs are recorded compactly (dictionaries as
per-iteration changes) so a 2,000-cell search does not cost 2,000 full copies.
"""

# Exact built-in types are the restricted value language.
# pylint: disable=unidiomatic-typecheck

import ast
import builtins
import copy
import dataclasses
import hashlib
import heapq
import inspect
import json
import random
import sys
import time as real_time
import types
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import compress, islice
from operator import is_not
from typing import Any

import numpy as np

from .grid_engine import is_cell
from .selectors import locate, parse, path_steps


class UnsupportedProgram(ValueError):
    """The source is outside the Python subset the policy runner accepts."""


FILENAME = "<search-policy-module>"
RECORDER = "__m8__"
_MISSING = object()


POLICY_MODULE = "search_policy_module"


_HELPER_FILENAME = "<search-policy-module:"


def helper_filename(name: str) -> str:
    """Compile-time file name of the policy's own helper module `name` (planner.py)."""
    return f"{_HELPER_FILENAME}{name}.py>"


def _own_module(module) -> bool:
    return module == POLICY_MODULE or str(module).startswith(f"{POLICY_MODULE}.")


def own_object(value) -> bool:
    """An instance of a class the policy itself defines (its `self`, a `Tree`),
    in approach.py or in one of its own helper modules."""
    return _own_module(getattr(type(value), "__module__", None)) and hasattr(
        value, "__dict__"
    )


def _generator(value) -> bool:
    """A random-number generator: Python's `random.Random`, numpy's Generator or
    RandomState (recognised without importing numpy)."""
    kind = type(value)
    return isinstance(value, random.Random) or (
        kind.__name__ in ("Generator", "RandomState")
        and kind.__module__.startswith("numpy.random")
    )


def _generator_state(value) -> Any:
    """Something that changes whenever the generator draws a number."""
    if isinstance(value, random.Random):
        return hash(value.getstate())
    if type(value).__name__ == "RandomState":
        state = value.get_state()
        return (state[2], hash(state[1].tobytes()))
    state = value.bit_generator.state
    inner = state.get("state")
    if isinstance(inner, dict) and "state" in inner:
        return inner["state"]
    return hash(repr(state))


def _big_array(value) -> bool:
    """A numeric numpy array of more than 64 numbers: snapshots do not copy it."""
    return (
        type(value).__name__ == "ndarray"
        and value.dtype.kind != "b"
        and value.size > 64
    )


def _hidden_value(value) -> Any:
    """A cheap fingerprint of a hidden value that can hold many items, else None.

    Single numbers, strings and small arrays cannot hold a tree or a to-do list
    (a call counter, a pose), so they are not watched.
    """
    kind = type(value)
    if _big_array(value):
        if value.size <= 1_000_000:
            return ("array", value.shape, hash(value.tobytes()))
        return ("array", value.shape, id(value))
    if kind in (list, dict, set, deque, tuple):
        return (kind.__name__, len(value))
    if own_object(value):
        return ("object", id(value))
    return None


def hidden_state(values: dict) -> dict[str, Any]:
    """Fingerprints of what snapshots do not hold and that can hold many items:
    numeric numpy arrays of more than 64 numbers, and the containers, big arrays
    and objects among the attributes of the policy's own objects (`self.x`),
    including own objects held in a short list, tuple or dict (`trees[0].q`)."""
    hidden: dict[str, Any] = {}
    for name, value in values.items():
        if name.startswith("__"):
            continue
        if _big_array(value):
            hidden[name] = _hidden_value(value)
            continue
        objects = [(name, value)]
        if type(value) in (list, tuple, dict) and len(value) <= ARRAY_WIDTH:
            items = value.items() if type(value) is dict else enumerate(value)
            objects = [
                (f"{name}[{json.dumps(k)}]", v)
                for k, v in items
                if type(k) in (str, int)
            ]
        for path, item in objects:
            if own_object(item):
                for key, attribute in vars(item).items():
                    fingerprint = _hidden_value(attribute)
                    if fingerprint is not None:
                        hidden[f"{path}.{key}"] = fingerprint
    return hidden


class RandomWatch:
    """Which part draws random numbers: the innermost running one when a random
    generator the policy can reach moves (Python's `random`, numpy's global
    generator, and generators in the policy's locals, objects and module)."""

    def __init__(self) -> None:
        # Sites that have drawn random numbers: their hidden state is watched.
        self.sites: set[str] = set()
        # Globals of approach.py and of every helper module it has imported so far.
        self.namespaces: list[dict] = []

    def learn(self, values: dict, generators: dict) -> None:
        """Generators visible from a run's first checkpoint."""
        sources = list(values.values())
        for namespace in self.namespaces:
            sources.extend(namespace.values())
        for value in sources:
            if _generator(value):
                generators[id(value)] = value
            elif own_object(value):
                for item in vars(value).values():
                    if _generator(item):
                        generators[id(item)] = item

    @staticmethod
    def state(generators: dict) -> tuple:
        """The joint state of every generator known so far in this call."""
        parts: list = [hash(random.getstate())]
        numpy = sys.modules.get("numpy")
        if numpy is not None:
            legacy = numpy.random.get_state()
            parts.append((legacy[2], hash(legacy[1].tobytes())))
        parts.extend(_generator_state(g) for g in generators.values())
        return tuple(parts)


class FakeClock:
    """The policy's own view of time while it is analyzed.

    A policy that plans "until 2 seconds have passed" would otherwise plan less
    while it is recorded (recording is slow), so its recorded episode would differ
    from its plain one. Every read of this clock advances it by `TICK` seconds and
    nothing else does, so a time budget becomes a fixed number of clock reads: the
    same with or without recording, on any machine. `sleep` advances it at once.
    """

    TICK = 1e-3
    START = 1_700_000_000.0

    def __init__(self) -> None:
        self.now = self.START
        self.reads = 0
        module = types.ModuleType("time", "Deterministic stand-in for `time`.")
        for name in dir(real_time):
            if not name.startswith("__"):
                setattr(module, name, getattr(real_time, name))
        for name in (
            "time",
            "monotonic",
            "perf_counter",
            "process_time",
            "thread_time",
        ):
            setattr(module, name, self.read)
        for name in ("time_ns", "monotonic_ns", "perf_counter_ns", "process_time_ns"):
            setattr(module, name, self.read_ns)
        setattr(module, "sleep", self.sleep)
        self.module = module

    def reset(self) -> None:
        """Every episode starts at the same time."""
        self.now = self.START

    def read(self) -> float:
        """One look at the clock: time moves on by one tick."""
        self.now += self.TICK
        self.reads += 1
        return self.now

    def read_ns(self) -> int:
        """The same reading in nanoseconds."""
        return int(self.read() * 1e9)

    def sleep(self, seconds: float) -> None:
        """Sleeping passes the time without waiting."""
        self.now += max(0.0, float(seconds))

    def importer(self, real_import: Callable) -> Callable:
        """`import time` (and `from time import ...`) in the policy gets this clock."""

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            # pylint: disable=redefined-builtin
            if level == 0 and name == "time":
                return self.module
            return real_import(name, globals, locals, fromlist, level)

        return fake_import


_SCALARS = frozenset({type(None), bool, int, float, str})
_CONTAINERS = (list, dict, deque, set)


def immutable(value, depth: int = 0) -> bool:
    """Scalars, strings and tuples of them: safe to keep by reference."""
    kind = type(value)
    if kind in _SCALARS:
        return True
    if kind is tuple and depth < 4:
        for item in value:
            if type(item) not in _SCALARS and not immutable(item, depth + 1):
                return False
        return True
    return False


def value_like(value, depth: int = 0) -> bool:
    """The restricted language of recorded values, nested at most four levels."""
    if immutable(value, depth):
        return True
    if depth >= 4:
        return False
    if type(value) in (list, deque, tuple):
        # A tuple holding lists (a record of containers) is copied like a list.
        return all(value_like(v, depth + 1) for v in value)
    if type(value) is set:
        return all(immutable(v, depth + 1) for v in value)
    if type(value) is dict:
        return all(
            immutable(k, depth + 1) and value_like(v, depth + 1)
            for k, v in value.items()
        )
    return False


OPAQUE = object()


_NUMPY_NUMBER_TYPES: dict[type, bool] = {}


def _numpy_number(value) -> bool:
    """A numpy boolean, integer or float scalar (recognised without importing numpy)."""
    kind = type(value)
    known = _NUMPY_NUMBER_TYPES.get(kind)
    if known is None:
        dtype = getattr(value, "dtype", None)
        known = (
            kind.__module__ == "numpy"
            and getattr(value, "ndim", None) == 0
            and getattr(dtype, "kind", "?") in ("b", "i", "u", "f")
        )
        if kind.__module__ == "numpy":
            _NUMPY_NUMBER_TYPES[kind] = known
    return known


# A numeric numpy array this small (a point, a pose, a rectangle's corners) is
# recorded as the numbers it holds; larger ones stay opaque.
SMALL_ARRAY = 64


def _small_array(value) -> bool:
    """A numpy array of at most SMALL_ARRAY booleans, integers or floats."""
    dtype = getattr(value, "dtype", None)
    return (
        type(value).__module__ == "numpy"
        and type(value).__name__ == "ndarray"
        and getattr(dtype, "kind", "?") in ("b", "i", "u", "f")
        and 1 <= getattr(value, "ndim", 0) <= 3
        and getattr(value, "size", SMALL_ARRAY + 1) <= SMALL_ARRAY
    )


# Bigger numeric arrays are recorded only when shaped like a sampling tree's
# storage (see `tree_array`), by the entries that changed since the last frame.
# A tree's points have 2 to 16 numbers: positions, poses, joint configurations.
TREE_COLUMNS = tuple(range(2, 17))
ARRAY_NESTING = 2  # arrays inside lists, tuples and dicts, this many levels down
ARRAY_WIDTH = 16  # containers with more items are not searched for arrays
ARRAY_BYTES = 64 * 2**20  # per run; beyond this the run's arrays are dropped


def tree_array(value) -> bool:
    """A numeric numpy array of more than SMALL_ARRAY numbers that a tree can be
    stored in: a table of points (rows of TREE_COLUMNS numbers) or a list of
    indices (integers). Grids, images and other arrays stay opaque."""
    if type(value).__name__ != "ndarray" or type(value).__module__ != "numpy":
        return False
    kind = getattr(value.dtype, "kind", "?")
    if value.size <= SMALL_ARRAY:
        return False
    if value.ndim == 2:
        return kind in ("i", "u", "f") and value.shape[1] in TREE_COLUMNS
    return value.ndim == 1 and kind in ("i", "u")


def tree_arrays(values: dict) -> dict[str, Any]:
    """Tree-shaped arrays among values, by path: a variable (`a`) or an item of a
    short list, tuple or dictionary (`ts[0]`, `tree["nodes"]`)."""
    found: dict[str, Any] = {}
    stack = [(name, value, 0) for name, value in values.items()]
    while stack:
        path, value, level = stack.pop()
        if tree_array(value):
            found[path] = value
        elif (
            level < ARRAY_NESTING
            and type(value) in (list, tuple, dict)
            and len(value) <= ARRAY_WIDTH
        ):
            items = value.items() if type(value) is dict else enumerate(value)
            for key, item in items:
                if type(key) in (str, int):
                    stack.append((f"{path}[{json.dumps(key)}]", item, level + 1))
    return found


def _numbers(value) -> bool:
    return type(value) in (int, float) or _numpy_number(value)


def _tree_part(value) -> Any:
    """An attribute value a tree can be kept in, as the RRT reader takes it: a
    number (a counter), a numpy array of indices or points (tree arrays, and
    lists of indices or of points converted), else None."""
    if type(value) is bool:
        return None
    if _numbers(value):
        return plain(value)
    if tree_array(value) or (
        _small_array(value) and getattr(value, "ndim", 0) in (1, 2)
    ):
        return value
    if type(value) not in (list, tuple) or not value:
        return None
    # Only reached for the policy's own objects, which numpy-using policies hold.
    if all(v is None or type(v) is int for v in value):
        return np.array([-1 if v is None else v for v in value], dtype=np.int64)
    first = value[0]
    size = len(first) if type(first) in (tuple, list) or _small_array(first) else 0
    if size not in TREE_COLUMNS:
        return None
    try:
        table = np.array(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return table if table.shape == (len(value), size) else None


def _policy_instance(value) -> bool:
    """The policy object itself (it answers `get_action`)."""
    return callable(getattr(type(value), "get_action", None))


def object_attributes(values: dict) -> dict[str, Any]:
    """What can hold a tree inside the policy's own helper objects (a `Tree`),
    by path (`trees[0].q`, `tree.n`): the object itself held in a variable or a
    short list, tuple or dictionary (see `tree_arrays`). The policy object is
    left out; its attributes are watched by the random-draw sign instead."""
    found: dict[str, Any] = {}
    stack = [(name, value, 0) for name, value in values.items()]
    while stack:
        path, value, level = stack.pop()
        if own_object(value):
            if not _policy_instance(value):
                for key, attribute in vars(value).items():
                    if key.startswith("__"):
                        continue
                    part = _tree_part(attribute)
                    if part is not None:
                        found[f"{path}.{key}"] = part
        elif (
            level < ARRAY_NESTING
            and type(value) in (list, tuple, dict)
            and len(value) <= ARRAY_WIDTH
        ):
            items = value.items() if type(value) is dict else enumerate(value)
            for key, item in items:
                if type(key) in (str, int):
                    stack.append((f"{path}[{json.dumps(key)}]", item, level + 1))
    return found


def point_value(value) -> tuple | None:
    """A value as a point (2 to 16 numbers), or None."""
    if not (
        (type(value) in (list, tuple) and len(value) in TREE_COLUMNS)
        or (_small_array(value) and getattr(value, "ndim", 0) == 1)
    ):
        return None
    converted = plain(value)
    if (
        type(converted) is tuple
        and len(converted) in TREE_COLUMNS
        and all(type(v) in (int, float) for v in converted)
    ):
        return converted
    return None


def _array_change(value, shadow) -> tuple | None:
    """How `value` differs from the previous frame's copy `shadow`: None if
    equal, ("n", shape, flat indices, new numbers) when few entries changed or
    rows were added, else a full read-only copy ("N", array)."""
    # Only reached with numpy arrays at hand, so numpy is already loaded.
    if (
        shadow is not None
        and shadow.dtype == value.dtype
        and shadow.shape[1:] == value.shape[1:]
    ):
        rows = min(len(shadow), len(value))
        new, old = value[:rows], shadow[:rows]
        differs = new != old
        if value.dtype.kind == "f":
            differs &= ~(np.isnan(new) & np.isnan(old))  # NaN that stays NaN
        # Row-major: the first rows' flat indices are the same in both arrays.
        index = np.flatnonzero(differs)
        if len(value) > rows:
            index = np.concatenate((index, np.arange(new.size, value.size)))
        if not len(index) and value.shape == shadow.shape:
            return None
        if 2 * len(index) <= value.size:
            return ("n", value.shape, index, value.reshape(-1)[index])
    full = value.copy()
    full.flags.writeable = False
    return ("N", full)


def _same_items(left: tuple, right: tuple) -> bool:
    """Tuple equality that treats a comparison numpy cannot decide as different."""
    try:
        return bool(left == right)
    except (ValueError, TypeError):
        return False


def _nested_tuple(value: Any) -> Any:
    return tuple(map(_nested_tuple, value)) if type(value) is list else value


def plain(value, depth: int = 0):
    """A copy with numpy numbers as Python numbers, or OPAQUE if anything is opaque.

    Small numeric arrays become nested tuples of their numbers.
    """
    kind = type(value)
    if kind in _SCALARS:
        return value
    if _numpy_number(value):
        return value.item()
    if _small_array(value):
        return _nested_tuple(value.tolist())
    if depth >= 4:
        return OPAQUE
    if kind is dict:
        pairs = []
        for key, item in value.items():
            key, item = plain(key, depth + 1), plain(item, depth + 1)
            if key is OPAQUE or item is OPAQUE:
                return OPAQUE
            pairs.append((key, item))
        return dict(pairs)
    if kind in (tuple, list, deque, set):
        items = []
        for item in value:
            item = plain(item, depth + 1)
            if item is OPAQUE:
                return OPAQUE
            items.append(item)
        if kind is deque:
            return deque(items, value.maxlen)
        return kind(items)
    return OPAQUE


GRID_LIMIT = 4_000_000


def boolean_grid(value) -> bool:
    """A numpy array of booleans (an occupancy map), recognised without numpy."""
    dtype = getattr(value, "dtype", None)
    return (
        type(value).__module__ == "numpy"
        and type(value).__name__ == "ndarray"
        and getattr(dtype, "kind", "?") == "b"
        and 1 <= getattr(value, "ndim", 0) <= 3
        and getattr(value, "size", GRID_LIMIT + 1) <= GRID_LIMIT
    )


def same_snapshot(left: dict, right: dict) -> bool:
    """Equal frame values; boolean grids compare element by element."""
    if left.keys() != right.keys():
        return False
    for name, value in left.items():
        other = right[name]
        if boolean_grid(value) or boolean_grid(other):
            if not (
                boolean_grid(value)
                and boolean_grid(other)
                and value.shape == other.shape
                and bool((value == other).all())
            ):
                return False
        elif value != other:
            return False
    return True


def holds_mutable(value, depth: int = 0) -> bool:
    """A list, dict, deque or set, or a tuple holding one: state that can change.

    A tuple of numbers or objects cannot itself gain or lose items, so it can
    never be a hidden worklist.
    """
    if type(value) in (list, dict, deque, set):
        return True
    if type(value) is tuple:
        return depth >= 4 or any(holds_mutable(v, depth + 1) for v in value)
    return False


def _members(value) -> Counter | None:
    """The objects a flat container holds, by identity (dictionary keys by value).

    For containers the snapshot language cannot hold by value. None when an item
    is itself a list, dict, deque or set: a worklist could hide inside it.
    """
    kind = type(value)
    if kind is dict:
        if any(type(v) in _CONTAINERS for v in value.values()):
            return None
        return Counter(k if immutable(k) else ("id", id(k)) for k in value)
    if kind in (list, deque, set):
        if any(type(v) in _CONTAINERS for v in value):
            return None
        return Counter(map(id, value))
    return None


def _skeleton(value, depth: int = 0):
    """Which items a container holds at every level: plain items by value, objects
    by identity, nested containers by their own skeleton (dictionary keys only, and
    the skeletons of container values; a tuple only through containers inside it).

    Two equal skeletons mean nothing was gained or lost anywhere inside. Beyond
    depth 4 the result never equals another one.
    """
    if depth >= 4:
        return object()
    kind = type(value)
    if kind is dict:
        return (
            dict,
            tuple(
                (k if immutable(k) else id(k), _skeleton(v, depth + 1))
                for k, v in value.items()
                if holds_mutable(v)
            ),
            tuple(k if immutable(k) else id(k) for k in value),
        )
    if kind is tuple:
        return (
            tuple,
            tuple(_skeleton(v, depth + 1) for v in value if holds_mutable(v)),
        )
    items = tuple(
        (
            _skeleton(v, depth + 1)
            if holds_mutable(v)
            else (v if immutable(v) else ("id", id(v)))
        )
        for v in value
    )
    return (kind, frozenset(items) if kind is set else items)


def policy_callable(value) -> bool:
    """A function or lambda written in the analyzed source (approach.py or one of its
    own helper modules), never a library call."""
    code = getattr(value, "__code__", None)
    return (
        callable(value)
        and code is not None
        and (
            code.co_filename == FILENAME
            or code.co_filename.startswith(_HELPER_FILENAME)
        )
    )


@dataclass(frozen=True)
class SelectionGuard:
    """A loop counter compared with a literal or a scalar input."""

    counter: str
    limit: str | int

    def __post_init__(self):
        if not self.counter.isidentifier() or self.counter.startswith("__"):
            raise ValueError("A selection counter must be a local variable")
        if isinstance(self.limit, str):
            path_steps(self.limit)
        elif type(self.limit) is not int or self.limit < 0:
            raise ValueError("Expected a nonnegative selection budget")

    def input_value(self, values: dict) -> int | None:
        """Read plain data only, including inherited class constants."""
        if isinstance(self.limit, int):
            return self.limit
        name, steps = path_steps(self.limit)
        value: Any = values.get(name)
        for kind, key in steps:
            if kind == "attr" and own_object(value):
                value = inspect.getattr_static(value, str(key), None)
            elif kind == "item" and type(value) in (tuple, list, dict):
                try:
                    value = value[key]
                except (KeyError, IndexError, TypeError):
                    return None
            else:
                return None
        return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class SearchEdit:
    """A declared live edit at one loop checkpoint of one run inside a call."""

    site: str
    ordinal: int
    visit: int
    operation: str
    selector: str
    entry: tuple | None = None
    cell: tuple | None = None
    value: int | float | None = None
    heap: bool = True


@dataclass(frozen=True)
class ProjectedPath:
    """Actual cells and their corresponding waypoint objects from one comprehension."""

    site: str
    cells: tuple
    points: tuple
    attribute: str | None = None

    def pairs(self) -> Iterator[tuple]:
        """Each returned cell and its corresponding observed waypoint."""
        return zip(self.cells, self.points, strict=True)

    def stored_in(self, value, *, require_identity: bool = True) -> bool:
        """Geometry compares waypoint values. Plan delivery requires the same objects."""
        if type(value) not in (list, tuple) or len(value) not in (
            len(self.points),
            len(self.points) + 1,
        ):
            return False
        if require_identity:
            return all(a is b for a, b in zip(self.points, value))
        return self.points == tuple(value[: len(self.points)])


class RunCapture:
    """Frames of one loop run: full first frame, then only what changed.

    Flat lists and dictionaries of immutable items are recorded incrementally:
    the previous frame's raw container is kept, positions or keys whose object
    changed are found with C-level identity comparisons, and only those items are
    converted (each numpy-holding tuple once per run). An immutable item with the
    same identity has the same value, so nothing is missed; a mutable item, an
    opaque one, or a key-order change falls back to a full snapshot.
    `incremental = False` keeps the plain full-snapshot encoder as a reference.
    """

    incremental = True

    def __init__(self) -> None:
        self.records: list[tuple[str, dict]] = []
        self.callables: dict[str, Callable] = {}
        self.returned_cell_path = False
        self.projected_paths: list[ProjectedPath] = []
        # (Predicate selector, conversion call site) -> observed cell centres.
        # None records a counterexample to a stable, single-valued readout.
        self.model_points: dict[tuple[str, str], dict[tuple, tuple] | None] = {}
        self._previous: dict[str, Any] = {}
        # Values outside the snapshot language must not look like absent state.
        # Accumulate names over the run, including containers lost in later frames.
        self.omitted_containers: set[str] = set()
        # Per frame, the variables whose container is a different object than in
        # the previous frame (a new list, not the old one edited). Ids are compared
        # only between consecutive frames. A reused address can make a replaced
        # container look edited in place, never the reverse, so errors are toward
        # "maybe a worklist".
        self.replaced: list[frozenset[str]] = []
        self._ids: dict[str, int] = {}
        # Raw containers as of the previous frame, and converted immutable items.
        self._raw: dict[str, Any] = {}
        self._memo: dict[int, tuple[Any, Any]] = {}
        # Flat containers of opaque items, followed by item identity: per frame,
        # (size, gained an item, lost an item, is a list or deque) since the
        # previous frame.
        self.members: list[dict[str, tuple[int, bool, bool, bool]]] = []
        self._members: dict[str, Counter] = {}
        # Size of every container variable in the previous frame, by value or not.
        self._sizes: dict[str, tuple[bool, int]] = {}
        # Per pass that drew random numbers (as the innermost running part): the
        # hidden values (numpy arrays, the policy's own objects) that changed.
        self.random_changes: list[frozenset[str]] = []
        # Passes that drew random numbers at all.
        self.random_passes = 0
        # Unrecordable containers with containers inside: their last skeleton.
        # They count as omitted only once their skeleton changes in the run.
        self._skeletons: dict[str, Any] = {}
        # Tree-shaped numpy arrays by path, as of the previous frame (copies),
        # the bytes their changes took, and whether the run outgrew ARRAY_BYTES.
        self._arrays: dict[str, Any] = {}
        self.array_bytes = 0
        self.arrays_dropped = False

    def record(self, kind: str, values: dict, side: dict | None = None) -> None:
        """Encode current values against the previous frame of this run (and
        `side` values for the RRT reader, see `_record_arrays`)."""
        if not self.records:
            self.callables = {
                k: v
                for k, v in values.items()
                if not k.startswith("__") and policy_callable(v)
            }
        encoded: dict[str, tuple] = {}
        # Each remembered value is tagged with its kind: V scalar/tuple, L flat
        # list, C nested list or tuple holding lists, D dictionary (kept as a
        # private copy), Q deque of immutable items, S set of immutable items,
        # A read-only boolean grid; P and U are list and dictionary changes.
        previous = self._previous
        seen = set()
        members: dict[str, tuple[int, bool, bool, bool]] = {}
        sizes: dict[str, tuple[bool, int]] = {}
        unrecorded: dict[str, Any] = {}
        for name, value in values.items():
            if name.startswith("__"):
                continue
            if type(value) in _CONTAINERS:
                sizes[name] = (False, len(value))
            if self.incremental and self._incremental(name, value, encoded):
                seen.add(name)
                continue
            self._raw.pop(name, None)
            recorded = self._encode(name, value, encoded)
            if not recorded:
                # numpy numbers are recorded as the plain numbers they hold.
                converted = plain(value)
                if converted is not OPAQUE:
                    recorded = self._encode(name, converted, encoded)
            if recorded:
                seen.add(name)
                continue
            unrecorded[name] = value
            if holds_mutable(value) and not self._follow(name, value, members, sizes):
                self._compare_skeleton(name, value, sizes)
        self._record_arrays(unrecorded, encoded, side)
        self._settle(values, members, sizes)
        for name in list(previous):
            if name not in seen:
                encoded[name] = ("X",)
                del previous[name]
                self._raw.pop(name, None)
        self.records.append((kind, encoded))
        ids = {
            name: id(value)
            for name, value in values.items()
            if type(value) in _CONTAINERS and not name.startswith("__")
        }
        old_ids = self._ids
        self.replaced.append(
            frozenset(name for name, ident in ids.items() if old_ids.get(name) != ident)
        )
        self._ids = ids

    def _record_arrays(
        self, unrecorded: dict, encoded: dict, side: dict | None = None
    ) -> None:
        """Record what only the RRT reader needs, by path: tree-shaped numpy
        arrays by their changes (tags N and n), what can hold a tree inside the
        policy's own helper objects (`trees[0].q`), and `side` values (a
        variable's earlier values in the pass, `target@0`; tag v).

        They are kept out of ordinary frames, so every other reader sees the
        same frames as before; `frames(arrays=True)` adds them by path.
        """
        if self.arrays_dropped:
            return
        found = tree_arrays(unrecorded) if unrecorded else {}
        if unrecorded:
            found.update(object_attributes(unrecorded))
        found.update(side or {})
        shadows = self._arrays
        for path, value in found.items():
            if type(value).__name__ != "ndarray":
                old = shadows.get(path)
                if type(old) is type(value) and old == value:
                    continue
                self._previous.pop(path, None)
                encoded[path] = ("v", value)
                shadows[path] = value
                continue
            old = shadows.get(path)
            item = _array_change(
                value, old if type(old).__name__ == "ndarray" else None
            )
            if item is None:
                continue
            # A variable that held a plain value before holds an array now.
            self._previous.pop(path, None)
            self._raw.pop(path, None)
            encoded[path] = item
            self.array_bytes += item[1].nbytes if item[0] == "N" else item[3].nbytes
            shadows[path] = value.copy()
        for path in [p for p in shadows if p not in found]:
            del shadows[path]
            encoded.setdefault(path, ("X",))
        if self.array_bytes > ARRAY_BYTES:
            # Too big to keep: the run's arrays read as absent from here on.
            self.arrays_dropped = True
            for path in shadows:
                encoded[path] = ("X",)
            shadows.clear()

    def _follow(self, name: str, value, members: dict, sizes: dict) -> bool:
        """Follow an unrecordable flat container by item identity.

        False when it must count as omitted: an item is itself a container, or
        the variable held plain items in the previous frame.
        """
        held = _members(value)
        was_opaque, size = self._sizes.get(name, (True, 0))
        if held is None or (not was_opaque and size) or name in self._skeletons:
            return False
        before = self._members.get(name, Counter())
        members[name] = (
            len(value),
            bool(held - before),
            bool(before - held),
            type(value) in (list, deque),
        )
        self._members[name] = held
        sizes[name] = (True, len(value))
        return True

    def _compare_skeleton(self, name: str, value, sizes: dict) -> None:
        """Unrecorded state that changed is not evidence of absence: omitted."""
        skeleton = _skeleton(value)
        sizes[name] = (True, len(value))
        was_opaque, size = self._sizes.get(name, (True, 0))
        old = self._skeletons.get(name)
        if (
            (not was_opaque and size)
            or name in self._members
            or (old is not None and old != skeleton)
        ):
            self.omitted_containers.add(name)
        self._skeletons[name] = skeleton

    def _settle(self, values: dict, members: dict, sizes: dict) -> None:
        """Close the frame's identity records: containers that dropped objects."""
        for name, (opaque, size) in sizes.items():
            was_opaque, old = self._sizes.get(name, (opaque, 0))
            if not was_opaque or opaque or not old:
                continue
            if size:
                # Objects replaced by plain items: not comparable either way.
                self.omitted_containers.add(name)
            else:
                members[name] = (0, False, True, type(values[name]) in (list, deque))
        self._members = {
            k: v for k, v in self._members.items() if k in members and members[k][0]
        }
        self._sizes = sizes
        self.members.append(members)

    def _item(self, value: Any) -> Any:
        """An immutable plain copy of one container item, or OPAQUE."""
        kind = type(value)
        if kind in _SCALARS:
            return value
        if kind is tuple:
            hit = self._memo.get(id(value))
            if hit is not None and hit[0] is value:
                return hit[1]
            converted = plain(value)
            if converted is OPAQUE or not immutable(converted):
                return OPAQUE
            self._memo[id(value)] = (value, converted)
            return converted
        if _numpy_number(value):
            return value.item()
        return OPAQUE

    def _incremental(self, name: str, value, encoded: dict) -> bool:
        """Record a flat list or dictionary from its changes; False to fall back."""
        kind = type(value)
        if kind is not list and kind is not dict:
            return False
        shadow = self._raw.get(name)
        if type(shadow) is kind and name in self._previous:
            delta = self._list_delta if kind is list else self._dict_delta
            if delta(name, value, shadow, encoded):
                return True
        # Full snapshot of the converted container.
        if kind is list:
            items = [self._item(v) for v in value]
            if any(v is OPAQUE for v in items):
                return False
            snapshot = tuple(items)
            if self._previous.get(name) != ("L", snapshot):
                encoded[name] = ("L", snapshot)
            self._raw[name] = list(value)
        else:
            pairs = [(self._item(k), self._item(v)) for k, v in value.items()]
            if any(k is OPAQUE or v is OPAQUE for k, v in pairs):
                return False
            encoded[name] = ("D", dict(pairs))
            self._raw[name] = dict(value)
        # A marker: the plain encoder sees no reusable previous state.
        self._previous[name] = ("R",) if kind is dict else ("L", snapshot)
        return True

    def _list_delta(self, name, value: list, old: list, encoded: dict) -> bool:
        common = min(len(old), len(value))
        changed = list(compress(range(common), map(is_not, value, old)))
        tail = value[len(old) :]
        if not changed and len(value) == len(old):
            return True
        patches = []
        for index in changed:
            item = self._item(value[index])
            if item is OPAQUE:
                return False
            patches.append((index, item))
        appended = [self._item(v) for v in tail]
        if any(v is OPAQUE for v in appended):
            return False
        encoded[name] = ("P", len(value), tuple(patches), tuple(appended))
        for index in changed:
            old[index] = value[index]
        del old[len(value) :]
        old.extend(tail)
        self._previous[name] = ("R",)
        return True

    def _dict_delta(self, name, value: dict, old: dict, encoded: dict) -> bool:
        keys = list(value)
        count = len(old)
        if len(keys) < count or keys[:count] != list(old):
            return False  # removed or reordered keys: take a full snapshot
        values = list(value.values())
        changed = list(
            compress(range(count), map(is_not, islice(values, count), old.values()))
        )
        changes = {}
        for index in (*changed, *range(count, len(keys))):
            key, item = self._item(keys[index]), self._item(values[index])
            if key is OPAQUE or item is OPAQUE:
                return False
            changes[key] = item
        if changes:
            encoded[name] = ("U", changes, ())
            for index in (*changed, *range(count, len(keys))):
                old[keys[index]] = values[index]
        return True

    def _encode(self, name: str, value, encoded: dict) -> bool:
        """Record one value if it is in the snapshot language; True if recorded."""
        previous = self._previous
        old = previous.get(name)
        if type(value) is dict:
            if (
                old is not None
                and old[0] == "D"
                and self._delta(name, value, old[1], encoded)
            ):
                return True
            if value_like(value):
                encoded[name] = ("D", copy.deepcopy(value))
                previous[name] = ("D", copy.deepcopy(value))
                return True
            return False
        if type(value) is list:
            snapshot = tuple(value)
            if old is not None and old[0] == "L" and _same_items(old[1], snapshot):
                # Equal to an already-checked immutable snapshot.
                return True
            if immutable(snapshot):
                encoded[name] = ("L", snapshot)
                previous[name] = ("L", snapshot)
                return True
            if value_like(value):
                if old is None or old[0] != "C" or old[1] != value:
                    encoded[name] = ("C", copy.deepcopy(value))
                    previous[name] = ("C", copy.deepcopy(value))
                return True
            return False
        if boolean_grid(value):
            if (
                old is None
                or old[0] != "A"
                or old[1].shape != value.shape
                or not (old[1] == value).all()
            ):
                grid = value.copy()
                grid.flags.writeable = False
                encoded[name] = ("A", grid)
                previous[name] = ("A", grid)
            return True
        if type(value) in (deque, set) and all(immutable(v) for v in value):
            snapshot = (
                ("Q", tuple(value), value.maxlen)
                if type(value) is deque
                else ("S", frozenset(value))
            )
            if old != snapshot:
                encoded[name] = snapshot
                previous[name] = snapshot
            return True
        if immutable(value):
            if (
                old is None
                or old[0] != "V"
                or type(old[1]) is not type(value)
                or old[1] != value
            ):
                encoded[name] = ("V", value)
                previous[name] = ("V", value)
            return True
        if type(value) is tuple and value_like(value):
            if old is None or old[0] != "C" or not _same_items(old[1], value):
                encoded[name] = ("C", copy.deepcopy(value))
                previous[name] = ("C", copy.deepcopy(value))
            return True
        return False

    @staticmethod
    def _delta(name: str, value: dict, old: dict, encoded: dict) -> bool:
        """Record changed and removed entries of a flat dictionary, if possible."""
        changes = {}
        for key, item in value.items():
            before = old.get(key, _MISSING)
            if before is item:
                continue
            try:
                changed = (
                    before is _MISSING
                    or type(before) is not type(item)
                    or bool(before != item)
                )
            except ValueError:
                # Values such as numpy arrays compare element by element.
                return False
            if changed:
                if not (immutable(key) and immutable(item)):
                    return False
                changes[key] = item
        removed: tuple = ()
        if len(old) + sum(k not in old for k in changes) != len(value):
            removed = tuple(k for k in old if k not in value)
        if changes or removed:
            encoded[name] = ("U", changes, removed)
            old.update(changes)
            for key in removed:
                del old[key]
        return True

    def frames(self, arrays: bool = False) -> Iterator[tuple[str, dict]]:
        """Reconstruct each frame's values.

        The yielded dict is reused: copy to keep. With `arrays`, tree-shaped
        numpy arrays are included too, by path (`a`, `ts[0]`), as arrays that
        later frames update in place, and so are what the policy's own helper
        objects hold (`trees[0].q`) and a variable's earlier values in each pass
        (`target@0`).
        """
        working: dict[str, Any] = {}
        for kind, encoded in self.records:
            for name, item in encoded.items():
                tag = item[0]
                if tag in ("N", "n", "v") and not arrays:
                    working.pop(name, None)
                elif tag == "v":
                    working[name] = item[1]
                elif tag == "N":
                    working[name] = item[1].copy()
                elif tag == "n":
                    current = working[name]
                    if current.shape != item[1]:
                        grown = current.__class__(item[1], current.dtype)
                        rows = min(len(current), item[1][0])
                        grown[:rows] = current[:rows]
                        current = working[name] = grown
                    current.reshape(-1)[item[2]] = item[3]
                elif tag == "V":
                    working[name] = item[1]
                elif tag == "L":
                    working[name] = list(item[1])
                elif tag in ("D", "C"):
                    working[name] = copy.deepcopy(item[1])
                elif tag == "Q":
                    working[name] = deque(item[1], item[2])
                elif tag == "S":
                    working[name] = set(item[1])
                elif tag == "A":
                    working[name] = item[1]
                elif tag == "P":
                    current = working[name]
                    for index, value in item[2]:
                        current[index] = value
                    del current[item[1] :]
                    current.extend(item[3])
                elif tag == "U":
                    current = working.setdefault(name, {})
                    current.update(item[1])
                    for key in item[2]:
                        del current[key]
                else:
                    working.pop(name, None)
            yield kind, working

    @property
    def length(self) -> int:
        """Number of recorded frames, including any edit frame."""
        return len(self.records)

    def finish(self) -> None:
        """Drop what only encoding needs (previous values, raw copies, the
        conversion memo); recorded frames stay readable."""
        self._previous = {}
        self._raw = {}
        self._memo = {}
        self._ids = {}
        self._members = {}
        self._sizes = {}
        self._skeletons = {}
        self._arrays = {}

    def release(self) -> None:
        """Drop everything, frames included, once a call's analysis is done."""
        self.finish()
        self.records.clear()
        self.replaced.clear()
        self.members.clear()
        self.random_changes.clear()
        self.projected_paths.clear()
        self.model_points.clear()


@dataclass
class RunRecord:
    """One execution of one loop inside one harness call."""

    site: str
    ordinal: int
    methods: tuple[str, ...]
    capture: RunCapture = field(default_factory=RunCapture)
    visits: int = 0
    exited: bool = False
    # Open calls of a recursive function's run (its "iterations" are calls).
    depth: int = 0
    # Runs started and frames recorded in the call before this run started.
    started_after: tuple[int, int] = (0, 0)
    # Random numbers drawn while this run was the innermost running part, since
    # its last checkpoint; and the hidden state at that checkpoint.
    drew: bool = False
    hidden: dict | None = None
    # Values bound in the current pass to names the loop body sets more than
    # once: each value as it stood when the name was set again (the last one
    # still live), recorded at the next checkpoint as `name@0`, `name@1`, ...
    bindings: dict = field(default_factory=dict)
    # A directly observed successor scan, linked by the tables it alone writes.
    scan_tables: tuple = ()
    scan_visits: set[int] | None = None
    selection_guard: SelectionGuard | None = None
    selection_limit: int | None = None
    edited_limit: int | None = None
    stable_limit: bool = True

    def scans_tables(self, parents: str, costs: str) -> bool:
        """The terminal inner loop writes both mapped tables."""
        return bool(parents and costs) and any(
            parse(parents) in group and parse(costs) in group
            for group in self.scan_tables
        )

    def scans_frontier(self, frontier: str) -> bool:
        """The observed successor loop appends to this path frontier."""
        return (parse(frontier),) in self.scan_tables

    def take_bindings(self) -> dict[str, tuple]:
        """The pass's bound values that are points, by `name@k`; then forget them."""
        found: dict[str, tuple] = {}
        for name, bound in self.bindings.items():
            bound[-1] = point_value(bound[-1])
            found.update(
                (f"{name}@{k}", value)
                for k, value in enumerate(bound)
                if value is not None
            )
        self.bindings = {}
        return found


@dataclass
class ReturnedCellPath:
    """A returned grid route and the loop invocation that first returned it."""

    source: list | tuple
    cells: tuple
    producer: RunRecord | None
    enclosing: frozenset[int]

    def unchanged(self, value) -> bool:
        """Check the container and each cell object in order."""
        return (
            value is self.source
            and len(value) == len(self.cells)
            and all(a is b for a, b in zip(value, self.cells))
        )


class Session:
    """Everything recorded during one harness call or one probe re-execution."""

    def __init__(
        self,
        capture: bool = True,
        edit: SearchEdit | None = None,
        clock: float | None = None,
        only: tuple[str, int] | None = None,
        watch_random: bool = True,
    ) -> None:
        self.capture = capture
        self.edit = edit
        # A probe compares only its edited run: (site, ordinal) of the one run whose
        # values are snapshotted. Every other run is still started and its frames
        # counted, so the order and position checks before the edit are unchanged.
        self.only = only
        # The random-draw watch belongs to ordinary runs; a probe (a counterfactual
        # re-execution) neither needs nor feeds it.
        self.watch_random = watch_random
        # A re-executed call starts from its original call's clock reading.
        self.clock = clock
        self.runs: list[RunRecord] = []
        # Boundary probes read the mapped root at the first iteration.
        self.on_first_visit: Callable[[RunRecord, dict], None] | None = None
        self.on_input_cell: Callable | None = None
        # Check 2 may replace one finished search result before its caller reads it.
        self.on_loop_exit: Callable[[RunRecord, dict], None] | None = None
        self.on_loop_result: Callable | None = None
        # Keep the actual container alive until the end of this call. Equal paths
        # returned by different searches must never acquire each other's readouts.
        self.returned_paths: dict[int, ReturnedCellPath] = {}
        self.on_method_exit: Callable[[], None] | None = None
        self.proposal_override: tuple[str, int, Callable] | None = None
        self.stack: list[str] = []
        self.edits = 0
        self._ordinals: dict[str, int] = {}
        # The run of each recursive function with calls still open.
        self.recursions: dict[str, RunRecord] = {}
        # Frames recorded so far, by every run of this call.
        self.frames = 0
        # Running parts, innermost last; random generators seen in this call.
        self.active: list[RunRecord] = []
        self.generators: dict[int, Any] = {}
        self.random_state: tuple | None = None

    def start(self, site: str) -> RunRecord:
        """Begin a run; ordinals number this site's runs within the call."""
        ordinal = self._ordinals.get(site, 0)
        self._ordinals[site] = ordinal + 1
        run = RunRecord(site, ordinal, tuple(self.stack))
        # An enclosing run still recording later is compared only up to here.
        run.started_after = (len(self.runs), self.frames)
        self.runs.append(run)
        return run

    def record(self, run: RunRecord, kind: str, values: dict) -> None:
        """One frame of one run, counted for the call (and snapshotted unless the
        session keeps only another run's values)."""
        side = run.take_bindings() if run.bindings else None
        if self.only is None or (run.site, run.ordinal) == self.only:
            run.capture.record(kind, values, side)
        self.frames += 1

    @property
    def watching(self) -> bool:
        """Whether checkpoints look for random draws."""
        return self.capture and self.watch_random


class Recorder:
    """The injected global; dispatches to the innermost active session."""

    def __init__(self) -> None:
        self.sessions: list[Session] = []
        self.random = RandomWatch()

    def _enclosing_runs(self, run: RunRecord) -> frozenset[int]:
        """Earlier loop tokens in the policy frames actually making this call.

        For `return helper()` the caller's exit checkpoint has already fired when
        the helper returns. Its token is still in that invocation's Python frame.
        """
        enclosing: set[int] = set()
        frame: types.FrameType | None = sys._getframe(1)
        while frame is not None:
            if frame.f_globals.get(RECORDER) is self:
                enclosing.update(
                    id(token)
                    for token in frame.f_locals.values()
                    if type(token) is RunRecord
                    and token.started_after[0] < run.started_after[0]
                )
            frame = frame.f_back
        return frozenset(enclosing)

    def loop_result(self, run: RunRecord | None, value):
        """Observe or replace the value of a return inside this exact loop run."""
        if run is None:
            return value
        session = self.sessions[-1]
        if session.on_loop_result is not None:
            value = session.on_loop_result(run, value)
        if (session.capture or session.on_loop_result is not None) and type(value) in (
            list,
            tuple,
        ):
            previous = session.returned_paths.get(id(value))
            if previous is not None and (
                id(run) not in previous.enclosing or not previous.unchanged(value)
            ):
                previous.producer = None
            if value and all(is_cell(c) for c in value):
                run.capture.returned_cell_path = True
                if previous is None:
                    session.returned_paths[id(value)] = ReturnedCellPath(
                        value, tuple(value), run, self._enclosing_runs(run)
                    )
        return value

    def projected_path(self, site: str, source, points: list) -> list:
        """Associate a one-to-one mapping with the loop that returned its input."""
        if self.sessions:
            found = self.sessions[-1].returned_paths.get(id(source))
            if found is not None and found.producer is not None:
                if (
                    found.unchanged(source)
                    and len(points) == len(found.cells)
                    and all(
                        type(p) is tuple
                        and len(p) == 2
                        and all(type(v) in (int, float) for v in p)
                        for p in points
                    )
                ):
                    found.producer.capture.projected_paths.append(
                        ProjectedPath(site, found.cells, tuple(points))
                    )
        return points

    def input_cell(self, site: str, expression: str, result):
        """Pass through a cell expression. Only a copied grid-input probe reads it."""
        if (
            self.sessions
            and (observe := self.sessions[-1].on_input_cell)
            and is_cell(result)
        ):
            # pylint: disable-next=protected-access
            observe(site, expression, result, sys._getframe(1))
        return result

    def model_point(self, site: str, parameter: str, result):
        """Observe a conversion used by the active search's own cell predicate."""
        if not self.sessions:
            return result
        session = self.sessions[-1]
        if not session.capture or session.edit or not session.active:
            return result
        frame = sys._getframe(1)
        # Match the live callable, including its receiver and closure. Two
        # occupancy predicates produced by one factory share a code object.
        for run in reversed(session.active):
            matched = False
            for name, function in run.capture.callables.items():
                code = function.__code__
                if (
                    code is not frame.f_code
                    or function.__globals__ is not frame.f_globals
                ):
                    continue
                receiver = getattr(function, "__self__", None)
                index = int(receiver is not None)
                if index >= code.co_argcount or code.co_varnames[index] != parameter:
                    continue
                local = frame.f_locals
                if (
                    receiver is not None
                    and local.get(code.co_varnames[0]) is not receiver
                ):
                    continue
                try:
                    if any(
                        local.get(key, _MISSING) is not value.cell_contents
                        for key, value in zip(
                            code.co_freevars, function.__closure__ or ()
                        )
                    ):
                        continue
                except ValueError:  # an empty closure cell
                    continue
                cell = local[parameter]
                if not is_cell(cell):
                    continue
                matched = True
                key = (name, site)
                pairs = run.capture.model_points.setdefault(key, {})
                if pairs is not None:
                    point = point_value(result)
                    if (
                        point is None
                        or len(point) != 2
                        or pairs.setdefault(cell, point) != point
                    ):
                        run.capture.model_points[key] = None
            if matched:
                break
        return result

    def proposal_for(self, site: str) -> Callable | None:
        """A candidate supplies proposals only inside its designated loop invocation."""
        if self.sessions:
            session = self.sessions[-1]
            override = session.proposal_override
            if override and site == override[0]:
                for run in reversed(session.active):
                    if run.site == site:
                        return override[2] if run.ordinal == override[1] else None
        return None

    def _moved(self, session: Session) -> None:
        """Random numbers drawn since the last checkpoint belong to the innermost
        running part (a planner's loop, not the loop that called the planner)."""
        state = self.random.state(session.generators)
        if session.random_state is not None and state != session.random_state:
            while session.active and session.active[-1].exited:
                session.active.pop()
            if session.active:
                session.active[-1].drew = True
        session.random_state = state

    def _pass(self, session: Session, run: RunRecord, values: dict) -> None:
        """At a checkpoint of `run`: did the pass that just ended draw random
        numbers while state the snapshots do not hold changed?"""
        if run.visits <= 1:
            known = len(session.generators)
            self.random.learn(values, session.generators)
            if len(session.generators) != known:
                # New generators join the baseline; finding one is not a draw.
                session.random_state = self.random.state(session.generators)
        run.capture.random_passes += run.drew
        if not run.drew and run.site not in self.random.sites:
            run.hidden = None
            return
        hidden = hidden_state(values)
        if run.drew:
            self.random.sites.add(run.site)
            if run.hidden is not None:
                changed = frozenset(
                    k
                    for k, v in hidden.items()
                    if k in run.hidden and run.hidden[k] != v
                )
                if changed:
                    run.capture.random_changes.append(changed)
        run.hidden = hidden
        run.drew = False

    @staticmethod
    def _stop(session: Session, run: RunRecord) -> None:
        """The run is no longer running."""
        run.hidden = None
        if run in session.active:
            session.active.remove(run)

    def begin(self, method: str) -> None:
        """Method entry, for attributing runs to helpers and harness calls."""
        if self.sessions:
            self.sessions[-1].stack.append(method)

    def end(self) -> None:
        """Method exit, including exits by exception."""
        if self.sessions and self.sessions[-1].stack:
            session = self.sessions[-1]
            try:
                if session.on_method_exit is not None:
                    session.on_method_exit()
            finally:
                session.stack.pop()

    def library(self, site: str, function):
        """A library graph search is about to run: one (unreadable) run of it."""
        if self.sessions:
            self.sessions[-1].start(site).exited = True
        return function

    def call(self, site: str, values: dict) -> RunRecord | None:
        """A recursive function was called: its arguments are one visit.

        The outermost call starts a run; calls nested inside it are its later
        visits, like the iterations of a loop.
        """
        if not self.sessions:
            return None
        session = self.sessions[-1]
        if session.watching:
            self._moved(session)
        run = session.recursions.get(site)
        if run is None or run.depth == 0:
            run = session.recursions[site] = session.start(site)
            session.active.append(run)
        run.depth += 1
        run.visits += 1
        if session.capture:
            session.record(run, "visit", values)
        if session.watching:
            self._pass(session, run, values)
        return run

    def returned(self, run: RunRecord | None) -> None:
        """A call of a recursive function ended (by return or exception)."""
        if run is None:
            return
        run.depth -= 1
        if run.depth == 0:
            # Only call entries are recorded: an exit frame would hold the
            # outermost call's own locals next to the deepest call's arguments.
            session = self.sessions[-1]
            if session.watching:
                self._moved(session)
            self._stop(session, run)
            run.exited = True
            run.capture.finish()

    def bound(self, run: RunRecord | None, name: str, value) -> None:
        """A name the loop body sets more than once was just set: the value it
        held until now is kept as it stands, and the new one is followed."""
        if run is None or not self.sessions or not self.sessions[-1].capture:
            return
        bound = run.bindings.setdefault(name, [])
        if bound:
            bound[-1] = point_value(bound[-1])
        bound.append(value)

    def enter(
        self, site: str, scan_tables: tuple = (), guard: tuple = (), values=None
    ) -> RunRecord | None:
        """A loop statement is about to run: one new run of this part."""
        if not self.sessions:
            return None
        session = self.sessions[-1]
        if session.watching:
            self._moved(session)
        run = session.start(site)
        if guard and session.capture:
            run.selection_guard = SelectionGuard(*guard)
            run.selection_limit = run.selection_guard.input_value(values)
        if (
            scan_tables
            and session.capture
            and (session.only is None or session.only == (site, run.ordinal))
        ):
            run.scan_tables = scan_tables
            run.scan_visits = set()
        session.active.append(run)
        return run

    def budget(self, run: RunRecord | None, value):
        """Observe the original guard operand once and apply a paired budget edit."""
        if run is not None and run.selection_guard is not None:
            if type(value) is not int or value != run.selection_limit:
                run.stable_limit = False
            if run.edited_limit is not None:
                return run.edited_limit
        return value

    def scan(self, run: RunRecord | None) -> None:
        """Observe entry to the scan even when its iterable is empty."""
        if run is not None and run.scan_visits is not None:
            run.scan_visits.add(run.visits)

    def visit(self, run: RunRecord | None, values: dict) -> None:
        """Before every loop test, including the final false test."""
        if run is None:
            return
        session = self.sessions[-1]
        index = run.visits
        run.visits += 1
        if index == 0 and session.on_first_visit is not None:
            session.on_first_visit(run, values)
        edit = session.edit
        if session.watching:
            self._moved(session)
        if session.capture:
            session.record(run, "visit", values)
        if session.watching:
            self._pass(session, run, values)
        if (
            edit is not None
            and edit.site == run.site
            and edit.ordinal == run.ordinal
            and edit.visit == index
        ):
            if edit.operation == "set_selection_budget":
                if (
                    run.selection_guard is None
                    or str(run.selection_guard.limit) != edit.selector
                    or type(edit.value) is not int
                    or edit.value < 0
                ):
                    raise ValueError("Invalid selection-budget intervention")
                run.edited_limit = edit.value
            else:
                apply_edit(values, edit)
            session.edits += 1
            if session.capture:
                session.record(run, "edited", values)

    def leave(self, run: RunRecord | None, values: dict, kind: str = "exit") -> None:
        """Loop termination: a false test or break ("exit"), or a return inside it."""
        if run is None:
            return
        session = self.sessions[-1]
        if session.watching:
            self._moved(session)
            self._pass(session, run, values)
        self._stop(session, run)
        run.exited = True
        if session.capture:
            session.record(run, kind, values)
            # A run is never recorded again after it ends.
            run.capture.finish()
        if session.on_loop_exit is not None:
            session.on_loop_exit(run, values)


def _move_row(table, index: int, entry) -> None:
    """Set one node of a list of points or a numpy table, keeping its form."""
    if type(table).__name__ == "ndarray":
        table[index] = entry
    else:
        item = table[index]
        table[index] = list(entry) if type(item) is list else entry


def _rows(table, stop: int):
    """The first `stop` nodes of a list of points or a numpy table, as an
    array, or None if they are not all points of one size."""
    try:
        rows = np.asarray(table[:stop], dtype=float)
    except (TypeError, ValueError):
        return None
    return rows if rows.ndim == 2 and len(rows) == stop else None


def _tree_copies(values: dict, target, index: int) -> list:
    """Other live tables holding the same nodes as `target` up to and including
    row `index` (a numpy mirror of a list tree, or the other way round): in a
    variable, a short list, tuple or dict, or a helper object's attribute."""
    prefix = _rows(target, index + 1)
    if prefix is None:
        return []
    found, seen = [], {id(target)}
    stack = [(value, 0) for value in values.values()]
    while stack:
        value, level = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if own_object(value) and not _policy_instance(value):
            stack.extend((v, level + 1) for v in vars(value).values())
            continue
        if type(value).__name__ == "ndarray" or (
            type(value) is list and len(value) > index and point_value(value[0])
        ):
            if len(value) > index and getattr(value, "ndim", 2) == 2:
                rows = _rows(value, index + 1)
                if (
                    rows is not None
                    and rows.shape == prefix.shape
                    and np.allclose(rows, prefix, rtol=1e-12, atol=1e-12)
                ):
                    found.append(value)
            continue
        if level < ARRAY_NESTING and type(value) in (list, tuple, dict):
            if len(value) <= ARRAY_WIDTH:
                items = value.values() if type(value) is dict else value
                stack.extend((v, level + 1) for v in items)
    return found


def apply_edit(values: dict, edit: SearchEdit) -> None:
    """Mutate the live container so aliases keep Python semantics."""
    if edit.operation == "move_node":
        # A sampling tree's node, in a list of points or a numpy table, which
        # may sit inside a tuple (`trees[0][0]`) or one of the policy's own
        # objects (`trees[0].q`); it is changed in place.
        name, steps = path_steps(edit.selector)
        target = values[name]
        for step, key in steps:
            if step == "attr" and own_object(target):
                target = getattr(target, str(key))
            elif step == "item" and type(target) in (list, tuple, dict):
                target = target[key]
            else:
                raise ValueError("Node paths enter lists, tuples, dicts and objects")
        if edit.cell is None or edit.entry is None:
            raise ValueError("A node edit names a node and its new point")
        (index,) = edit.cell
        if type(target).__name__ != "ndarray" and type(target) is not list:
            raise ValueError("Node edits need a live list or array")
        # A tree kept twice (a list and a numpy mirror the nearest-node search
        # reads) is one tree: the node moves in every copy.
        for copy_ in [target, *_tree_copies(values, target, index)]:
            _move_row(copy_, index, edit.entry)
        return
    container, key = locate(values, edit.selector)
    target = container[key]
    if edit.operation == "raise":
        if type(target) is not dict or edit.cell not in target:
            raise ValueError("Cost edits need a live dictionary entry")
        target[edit.cell] = edit.value
        return
    if type(target) not in (list, deque):
        raise ValueError("Frontier edits require a live list or deque")
    if edit.operation == "set_queued_cost":
        set_queued_cost(target, edit)
    elif edit.operation == "clear":
        target.clear()
    elif edit.operation == "drop":
        del target[drop_index(target, edit.entry)]
        if edit.heap:
            # The heap layout's own invariant, restored after removing an entry.
            heapq.heapify(target)
    elif edit.operation == "drop_cell":
        kept = drop_cell_entries(target, edit.cell)
        target.clear()
        target.extend(kept)
        if edit.heap:
            heapq.heapify(target)
    else:
        raise ValueError("Unknown search edit")


def set_queued_cost(frontier, edit: SearchEdit) -> None:
    """Edit only the fitted cost fields of the single initial heap entry."""
    if len(frontier) != 1 or not edit.entry:
        raise ValueError("A queued-cost edit requires the single root entry")
    (old,) = frontier
    if (
        type(old) is not tuple
        or len(old) != len(edit.entry) + 2
        or old[-1] != edit.cell
    ):
        raise ValueError("The root entry does not match the declared layout")
    frontier[0] = (old[0], *edit.entry, old[-1])


def entry_view(entry) -> Any:
    """A frontier entry as (priority, cell), or the cell itself.

    Extra numbers between the priority and the cell (tie-breakers) are dropped.
    """
    if type(entry) in (tuple, list) and entry and is_cell(entry[0]):
        return tuple(entry)
    if type(entry) is tuple and len(entry) >= 2 and type(entry[-1]) is tuple:
        return (entry[0], entry[-1])
    return entry


def drop_index(frontier, view) -> int:
    """Position of the first entry whose view equals `view`."""
    for index, entry in enumerate(frontier):
        if entry_view(entry) == view:
            return index
    raise ValueError("The frontier holds no such entry")


def entry_cell(entry) -> Any:
    """The cell a frontier entry holds."""
    if type(entry) in (tuple, list) and entry and is_cell(entry[0]):
        return entry[-1]
    view = entry_view(entry)
    return view if view is entry else view[1]


def drop_cell_entries(frontier, cell) -> list:
    """Every entry except those of one cell, for any entry layout."""
    kept = [entry for entry in frontier if entry_cell(entry) != cell]
    if len(kept) == len(frontier):
        raise ValueError("The frontier holds no entry for this cell")
    return kept


class _ReturnCheckpoints(ast.NodeTransformer):
    """Record a termination checkpoint before each return inside one loop body."""

    def __init__(self, token: str) -> None:
        self.token = token

    def visit_Return(self, node: ast.Return):  # pylint: disable=invalid-name
        """`return value` ends the loop's run here, as the method's algorithm does."""
        leave = ast.parse(f"{RECORDER}.leave({self.token}, locals(), 'return')").body[0]
        ast.copy_location(leave, node)
        if node.value is not None:
            node.value = ast.Call(
                ast.Attribute(
                    ast.Name(RECORDER, ast.Load()), "loop_result", ast.Load()
                ),
                [ast.Name(self.token, ast.Load()), node.value],
                [],
            )
        return [leave, node]

    def _skip(self, node):
        # A nested function's returns do not end this loop.
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = _skip  # type: ignore[assignment]
    visit_ClassDef = visit_Lambda = _skip  # type: ignore[assignment]


# Library routines that are graph searches by definition (path searches only).
LIBRARY_SEARCHES = {
    "scipy.sparse.csgraph": {
        "dijkstra",
        "shortest_path",
        "bellman_ford",
        "johnson",
        "floyd_warshall",
        "yen",
        "breadth_first_order",
        "depth_first_order",
        "breadth_first_tree",
        "depth_first_tree",
    },
    "networkx": {
        "shortest_path",
        "shortest_path_length",
        "all_shortest_paths",
        "astar_path",
        "astar_path_length",
        "dijkstra_path",
        "dijkstra_path_length",
        "bidirectional_dijkstra",
        "single_source_dijkstra",
        "single_source_dijkstra_path",
        "single_source_dijkstra_path_length",
        "multi_source_dijkstra",
        "bellman_ford_path",
        "bfs_tree",
        "dfs_tree",
        "bfs_edges",
        "dfs_edges",
        "has_path",
    },
    "skimage.graph": {
        "route_through_array",
        "MCP",
        "MCP_Geometric",
        "MCP_Connect",
        "MCP_Flexible",
        "shortest_path",
    },
}


def import_aliases(tree: ast.AST) -> dict[str, str]:
    """Local names bound by imports anywhere in the module, to their full paths."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]
                    aliases[head] = head
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def library_search(func: ast.expr, aliases: dict[str, str]) -> str | None:
    """The full name of a library graph search this callee resolves to, if any."""
    parts = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in aliases:
        return None
    full = ".".join([aliases[func.id], *reversed(parts)])
    for package, names in LIBRARY_SEARCHES.items():
        if full.startswith(package + ".") and full.rsplit(".", 1)[1] in names:
            return full
    return None


def _iterated(iterable) -> str | None:
    """The variable a `for` loop iterates directly (`xs`, or `enumerate(xs)`).

    Python reads such a list lazily, by position, so items appended during the
    loop are visited too.
    """
    if (
        isinstance(iterable, ast.Call)
        and isinstance(iterable.func, ast.Name)
        and iterable.func.id == "enumerate"
        and len(iterable.args) == 1
    ):
        iterable = iterable.args[0]
    return iterable.id if isinstance(iterable, ast.Name) else None


def _names(target) -> list[str]:
    """Plain names bound by a loop target (`i`, `(x, y)`, `[a, b]`)."""
    return [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]


# Expressions that build a new value (never an alias of an existing container).
_NEW_VALUES = (
    ast.Call,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.JoinedStr,
)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _scope_walk(node: ast.AST) -> Iterator[ast.AST]:
    """Nodes under `node` that belong to its own function (no nested scopes)."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(
            c for c in ast.iter_child_nodes(current) if not isinstance(c, _SCOPES)
        )


def read_names(node) -> list[str]:
    """Variables read anywhere in a loop or function (its own scope only)."""
    return sorted(
        {
            n.id
            for n in _scope_walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
    )


def _mentioned(node) -> set[str]:
    return {n.id for n in _scope_walk(node) if isinstance(n, ast.Name)}


def _rebound(target) -> list[str]:
    """Names a plain assignment target rebinds (not `a[i] = ...` or `a.x = ...`)."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Starred):
        return _rebound(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names = [_rebound(t) for t in target.elts]
        return [n for group in names for n in group] if all(names) else []
    return []


def _self_recursive(function: ast.FunctionDef) -> bool:
    """Calls itself by name, or as `self.name(...)` / `cls.name(...)`."""
    for node in _scope_walk(function):
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            return False
    for node in _scope_walk(function):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == function.name:
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr == function.name
            and isinstance(func.value, ast.Name)
            and func.value.id in ("self", "cls")
        ):
            return True
    return False


def _split_docstring(body: list) -> tuple[list, list]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return [body[0]], body[1:]
    return [], body


def _loads(node) -> set[str]:
    """Variables an expression or statement reads (`x += 1` and `x[i] = v` read x)."""
    names = {
        n.id
        for n in _scope_walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    if isinstance(node, ast.AugAssign):
        names.update(_names(node.target))
    return names


def _root(value) -> str | None:
    """`x`, `x.a` or `x[k]` (any depth) is rooted at x; other values have no root."""
    while isinstance(value, (ast.Attribute, ast.Subscript)):
        value = value.value
    return value.id if isinstance(value, ast.Name) else None


def _bindings(statement) -> list[tuple]:
    """(target, value) pairs of a simple assignment. Unpacking an equally long
    tuple or list (`a, b = x[0], x[1]`) pairs each name with its own value."""
    if isinstance(statement, ast.Assign):
        value, targets = statement.value, statement.targets
    elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
        value, targets = statement.value, [statement.target]
    else:
        return []
    pairs: list[tuple] = []
    for target in targets:
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
            and not any(isinstance(e, ast.Starred) for e in (*target.elts, *value.elts))
        ):
            pairs.extend(zip(target.elts, value.elts))
        else:
            pairs.append((target, value))
    return pairs


def _resets(statement, stored: set) -> set[str]:
    """Variables a simple statement surely rebinds to a value of this iteration.

    Rebinding to `x`, `x.a` or `x[k]` where x is not assigned in the loop is an
    alias of outside state (`q = self.queue`, `a, b = trees[0], trees[1]`), so
    it does not count.
    """
    found = set()
    for target, value in _bindings(statement):
        root = _root(value)
        if root is None or root in stored:
            found.update(_rebound(target))
    return found


def _late_reads(block: list, assigned: set, stored: set, found: tuple) -> None:
    """Variables read in `block` before this iteration surely rebinds them.

    `found` is (late, rebound): reads not preceded by a rebinding, and every
    variable some statement rebinds (for-statement variables included).
    """
    late, rebound = found
    current = set(assigned)

    def check(*nodes) -> None:
        for node in nodes:
            if node is not None:
                late.update(_loads(node) - current)

    for statement in block:
        if isinstance(statement, (ast.For, ast.AsyncFor)):
            check(statement.iter)
            rebound.update(_names(statement.target))
            inner = current | set(_names(statement.target))
            _late_reads(statement.body, inner, stored, found)
            _late_reads(statement.orelse, current, stored, found)
        elif isinstance(statement, (ast.While, ast.If)):
            check(statement.test)
            _late_reads(statement.body, current, stored, found)
            _late_reads(statement.orelse, current, stored, found)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            check(*(item.context_expr for item in statement.items))
            bound = {
                n
                for item in statement.items
                if item.optional_vars is not None
                for n in _rebound(item.optional_vars)
            }
            _late_reads(statement.body, current | bound, stored, found)
        elif isinstance(statement, ast.Try):
            _late_reads(statement.body, current, stored, found)
            for handler in statement.handlers:
                check(handler.type)
                named = {handler.name} if handler.name else set()
                _late_reads(handler.body, current | named, stored, found)
            _late_reads(statement.orelse, current, stored, found)
            _late_reads(statement.finalbody, current, stored, found)
        elif isinstance(statement, _SCOPES):
            continue
        else:
            check(statement)
            resets = _resets(statement, stored)
            rebound |= resets
            current |= resets


def iteration_local(loop: ast.For | ast.While) -> set[str]:
    """Variables every read of which, in one iteration, follows a rebinding of
    them earlier in that iteration (in the same block or an enclosing one).

    Whatever they held at the end of the previous iteration is never read, so
    they cannot carry items from one iteration to the next.
    """
    stored = {
        n.id
        for n in _scope_walk(loop)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    late: set = set()
    if isinstance(loop, ast.While):
        late |= _loads(loop.test)
        start: set = set()
    else:
        start = set(_names(loop.target))
    rebound = set(start)
    _late_reads(loop.body, start, stored, (late, rebound))
    return rebound - late


def fresh_names(loop: ast.For | ast.While) -> list[str]:
    """Variables that cannot carry items from one iteration of `loop` to the next.

    A `for` statement's variables (the loop's own and nested ones) are set by
    their iterator. A variable whose first use in the body is a top-level
    assignment of a newly built value (a call, a literal, a comprehension, an
    operator result) drops whatever it held: it is a per-iteration value. So
    does any variable that is iteration-local (see `iteration_local`).
    """
    fresh = {
        name
        for node in _scope_walk(loop)
        if isinstance(node, (ast.For, ast.AsyncFor))
        for name in _names(node.target)
    }
    seen = _mentioned(loop.test) if isinstance(loop, ast.While) else set()
    for statement in loop.body:
        pairs = _bindings(statement)
        # Everything the right-hand side reads, all of it before any name is
        # rebound (`x, y = y + 1, x + 1` reads the old x).
        used = seen.union(*(_mentioned(value) for _, value in pairs))
        for target, value in pairs:
            if isinstance(value, _NEW_VALUES):
                fresh.update(n for n in _rebound(target) if n not in used)
        seen |= _mentioned(statement)
    return sorted(fresh | iteration_local(loop))


def _indexed_writes(statements: Iterable[ast.stmt]) -> Iterator[tuple[tuple, str]]:
    """Literal table selectors and index expressions written in this scope."""
    for stmt in _own_statements(statements):
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                for node in ast.walk(target):
                    if isinstance(node, ast.Subscript) and isinstance(
                        node.ctx, ast.Store
                    ):
                        try:
                            yield parse(ast.unparse(node.value)), ast.dump(node.slice)
                        except ValueError:
                            continue


def _successor_scan(loop: ast.While) -> tuple:
    """Locate a direct scan that alone writes the mapped tables at the same key."""
    scans = [stmt for stmt in loop.body if isinstance(stmt, ast.For)]
    if len(scans) != 1:
        return None, ()
    (scan,) = scans
    elsewhere = {
        table for table, _ in _indexed_writes(s for s in loop.body if s is not scan)
    }
    by_key: dict = {}
    for table, key in _indexed_writes(scan.body):
        if table not in elsewhere:
            by_key.setdefault(key, set()).add(table)
    groups = tuple(
        tuple(sorted(group, key=repr)) for group in by_key.values() if len(group) >= 2
    )
    return scan, groups


def _path_scan(statements: list) -> Iterator[tuple[list, ast.For]]:
    """Successor loops can sit inside the path-depth guard."""
    for stmt in statements:
        if isinstance(stmt, ast.For):
            yield statements, stmt
        elif isinstance(stmt, ast.If):
            yield from _path_scan(stmt.body)
            yield from _path_scan(stmt.orelse)


def _selection_guard(loop: ast.While, token: str) -> tuple:
    """Wrap one conjunct counter < limit without evaluating the operand twice."""
    operands = (
        loop.test.values
        if isinstance(loop.test, ast.BoolOp) and isinstance(loop.test.op, ast.And)
        else [loop.test]
    )
    found = []
    for expr in operands:
        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
            continue
        if isinstance(expr.ops[0], ast.Lt):
            counter, bound = expr.left, expr.comparators[0]
        elif isinstance(expr.ops[0], ast.Gt):
            bound, counter = expr.left, expr.comparators[0]
        else:
            continue
        if not isinstance(counter, ast.Name):
            continue
        if isinstance(bound, ast.Constant):
            if type(bound.value) is not int:
                continue
            limit: str | int = bound.value
        else:
            limit = ast.unparse(bound)
        try:
            guard = SelectionGuard(counter.id, limit)
        except (ValueError, SyntaxError):
            continue
        found.append((expr, bound, guard))
    if len(found) != 1:
        return ()
    expr, bound, guard = found[0]
    read = ast.Call(
        ast.Attribute(ast.Name(RECORDER, ast.Load()), "budget", ast.Load()),
        [ast.Name(token, ast.Load()), bound],
        [],
    )
    if expr.left is bound:
        expr.left = read
    else:
        expr.comparators[0] = read
    return guard.counter, guard.limit


def _guard_margins(loop: ast.While) -> tuple:
    """Propose literal additive margins from early-continue comparisons."""
    margins = set()
    for stmt in loop.body:
        if not (
            isinstance(stmt, ast.If)
            and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.Continue)
            and isinstance(stmt.test, ast.Compare)
        ):
            continue
        for operand in (stmt.test.left, *stmt.test.comparators):
            if isinstance(operand, ast.BinOp) and isinstance(operand.op, ast.Add):
                for term in (operand.left, operand.right):
                    if (
                        isinstance(term, ast.Constant)
                        and isinstance(term.value, (float, int))
                        and not isinstance(term.value, bool)
                        and 0 < term.value <= sys.float_info.max
                    ):
                        margins.add(float(term.value))
    return tuple(sorted(margins))


def _model_point_calls(function: ast.FunctionDef) -> dict[ast.Call, str]:
    """Unary calls on an input whose result flows into the predicate's answer."""
    nodes = list(_scope_walk(function))
    writes = Counter(
        n.id
        for n in nodes
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    )
    parameters = {
        a.arg for a in (*function.args.posonlyargs, *function.args.args)
    } - writes.keys()
    if not parameters:
        return {}
    definitions = {
        name: value
        for stmt in nodes
        for target, value in _bindings(stmt)
        for name in _rebound(target)
        if writes[name] == 1
    }
    aliases = {
        name: expr.id
        for name, expr in definitions.items()
        if isinstance(expr, ast.Name)
    }
    expressions = [
        n.value for n in nodes if isinstance(n, ast.Return) and n.value is not None
    ]
    expressions.extend(
        n.test
        for n in nodes
        if isinstance(n, (ast.If, ast.While))
        and any(isinstance(child, ast.Return) for child in _scope_walk(n))
    )
    calls = {}
    while expressions:
        for node in _scope_walk(expressions.pop()):
            if isinstance(node, ast.Name) and node.id in definitions:
                expressions.append(definitions.pop(node.id))
            if isinstance(node, ast.Call) and len(node.args) + len(node.keywords) == 1:
                arg = node.args[0] if node.args else node.keywords[0].value
                if isinstance(arg, ast.Name):
                    name = arg.id
                    seen = set()
                    while name in aliases and name not in seen:
                        seen.add(name)
                        name = aliases[name]
                    if name in parameters:
                        calls[node] = name
    return calls


class _Transformer(ast.NodeTransformer):
    """Wrap loops and methods. A candidate replay can patch one loop before wrapping.

    Every `while` loop is a part. A `for` loop is a part when no other loop of the
    same function encloses it: an inner `for` (a search's neighbour loop) would
    otherwise start a recorded run on every expansion, and the loop around it
    already sees its effects.
    """

    def __init__(
        self,
        source: str,
        aliases: dict[str, str] | None = None,
        file: str = "",
        loop_patch: Callable | None = None,
    ) -> None:
        self.lines = source.splitlines()
        self.aliases = aliases or {}
        self.loop_patch = loop_patch
        # A helper module's sites are named after its file (planner.py:12:8:While);
        # approach.py keeps plain line:column:kind names.
        self.file = file
        self.prefix = f"{file}:" if file else ""
        self.sites: dict[str, dict] = {}
        self.functions: list[str] = []
        self.model_calls: dict[ast.Call, str] = {}
        # Enclosing loop sites (None for an unwatched loop) of the current function.
        self.loops: list[str | None] = []

    def visit_FunctionDef(self, node: ast.FunctionDef):  # pylint: disable=invalid-name
        """Track the enclosing function; a self-recursive function is a part.

        Its calls are its iterations: each call's arguments are recorded on
        entry, in one run per outermost call.
        """
        recursive = isinstance(node, ast.FunctionDef) and _self_recursive(node)
        self.functions.append(node.name)
        site = None
        if recursive:
            site = f"{self.prefix}{node.lineno}:{node.col_offset}:Recursion"
            self.sites[site] = {
                "kind": "recursion",
                "line": node.lineno,
                "function": ".".join(self.functions),
                "source": self.lines[node.lineno - 1].strip(),
                "parent": None,
                "fresh": [],
                "read": read_names(node),
                **self._file(),
            }
        outer, self.loops = self.loops, []
        outer_calls = self.model_calls
        self.model_calls = (
            _model_point_calls(node) if isinstance(node, ast.FunctionDef) else {}
        )
        self.generic_visit(node)
        self.model_calls = outer_calls
        self.loops = outer
        self.functions.pop()
        if site is not None:
            token = f"__call_{node.lineno}_{node.col_offset}__"
            enter = ast.parse(f"{token} = {RECORDER}.call({site!r}, locals())").body[0]
            leave = ast.parse(f"{RECORDER}.returned({token})").body[0]
            docstring, body = _split_docstring(node.body)
            guarded = ast.Try(body or [ast.Pass()], [], [], [leave])
            for statement in (enter, guarded, leave):
                ast.copy_location(statement, node)
            node.body = [*docstring, enter, guarded]
        return node

    visit_ClassDef = visit_FunctionDef  # type: ignore[assignment]
    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def _file(self) -> dict:
        """A helper module's sites say which file they are in."""
        return {"file": self.file} if self.file else {}

    def visit_Tuple(self, node: ast.Tuple):  # pylint: disable=invalid-name
        """Expose two scalar conversions without evaluating their operands again."""
        if not (
            isinstance(node.ctx, ast.Load)
            and len(node.elts) == 2
            and all(
                isinstance(e, ast.Call) and len(e.args) == 1 and not e.keywords
                for e in node.elts
            )
            and any(isinstance(n, ast.Subscript) for n in ast.walk(node))
        ):
            return self.generic_visit(node)
        expression = ast.unparse(node)
        self.generic_visit(node)
        site = f"{self.prefix}{node.lineno}:{node.col_offset}:Tuple"
        return ast.copy_location(
            ast.Call(
                ast.Attribute(ast.Name(RECORDER, ast.Load()), "input_cell", ast.Load()),
                [ast.Constant(site), ast.Constant(expression), node],
                [],
            ),
            node,
        )

    def visit_ListComp(self, node: ast.ListComp):  # pylint: disable=invalid-name
        """Keep the original comprehension and observe ordered, unfiltered maps."""
        self.generic_visit(node)
        if len(node.generators) != 1:
            return node
        gen = node.generators[0]
        if (
            gen.ifs
            or gen.is_async
            or not isinstance(gen.iter, ast.Name)
            or _loads(node.elt).isdisjoint(_names(gen.target))
        ):
            return node
        site = f"{self.prefix}{node.lineno}:{node.col_offset}:ListComp"
        return ast.copy_location(
            ast.Call(
                ast.Attribute(
                    ast.Name(RECORDER, ast.Load()), "projected_path", ast.Load()
                ),
                [ast.Constant(site), copy.deepcopy(gen.iter), node],
                [],
            ),
            node,
        )

    def _site(self, node, kind: str, **extra) -> str:
        site = f"{self.prefix}{node.lineno}:{node.col_offset}:{kind}"
        parents = [s for s in self.loops if s]
        self.sites[site] = {
            "kind": "loop",
            "loop": kind.lower(),
            "line": node.lineno,
            "function": ".".join(self.functions),
            "source": self.lines[node.lineno - 1].strip(),
            "parent": parents[-1] if parents else None,
            "fresh": fresh_names(node),
            "read": read_names(node),
            **extra,
            **self._file(),
        }
        return site

    def visit_Call(self, node: ast.Call):  # pylint: disable=invalid-name
        """A library graph search becomes a site recorded each time it runs."""
        self.generic_visit(node)
        full = library_search(node.func, self.aliases)
        if full is None:
            if node in self.model_calls:
                site = f"{self.prefix}{node.lineno}:{node.col_offset}:Call"
                return ast.copy_location(
                    ast.Call(
                        ast.Attribute(
                            ast.Name(RECORDER, ast.Load()), "model_point", ast.Load()
                        ),
                        [
                            ast.Constant(site),
                            ast.Constant(self.model_calls[node]),
                            node,
                        ],
                        [],
                    ),
                    node,
                )
            return node
        site = f"{self.prefix}{node.lineno}:{node.col_offset}:Library"
        parents = [s for s in self.loops if s]
        self.sites[site] = {
            "kind": "library",
            "call": full,
            "line": node.lineno,
            "function": ".".join(self.functions),
            "source": self.lines[node.lineno - 1].strip(),
            "parent": parents[-1] if parents else None,
            **self._file(),
        }
        node.func = ast.Call(
            ast.Attribute(ast.Name(RECORDER, ast.Load()), "library", ast.Load()),
            [ast.Constant(site), node.func],
            [],
        )
        return node

    def visit_For(self, node: ast.For):  # pylint: disable=invalid-name
        """Before each iteration's body, at exit, and at a return inside it."""
        if self.loops:
            self.loops.append(None)
            self.generic_visit(node)
            self.loops.pop()
            return node
        site = self._site(node, "For", iterates=_iterated(node.iter))
        if self.loop_patch:
            self.loop_patch(site, node)
        self.loops.append(site)
        self.generic_visit(node)
        self.loops.pop()
        token = f"__run_{node.lineno}_{node.col_offset}__"
        start = ast.parse(f"{token} = {RECORDER}.enter({site!r})").body[0]
        visit = ast.parse(f"{RECORDER}.visit({token}, locals())").body[0]
        leave = ast.parse(f"{RECORDER}.leave({token}, locals())").body[0]
        node.body = _note_bindings(node.body, token, _set_twice(node.body))
        rewriter = _ReturnCheckpoints(token)
        body = [rewriter.visit(statement) for statement in node.body]
        body = [
            s for item in body for s in (item if isinstance(item, list) else [item])
        ]
        node.body = [visit, *body]
        result = [start, node, leave]
        for statement in result:
            ast.copy_location(statement, node)
        return result

    def visit_While(self, node: ast.While):  # pylint: disable=invalid-name
        """Before each test, after exit, and a fresh run on every loop entry."""
        site = self._site(node, "While")
        margins = _guard_margins(node)
        if margins:
            self.sites[site]["guard_margins"] = margins
        if self.loop_patch:
            self.loop_patch(site, node)
        scan, tables = _successor_scan(node)
        container = node.body
        if not tables:
            scans = list(_path_scan(node.body))
            if len(scans) == 1:
                container, scan = scans[0]
                destinations = set()
                for stmt in _own_statements(scan.body):
                    if not isinstance(stmt, ast.Expr) or not isinstance(
                        stmt.value, ast.Call
                    ):
                        continue
                    method = stmt.value.func
                    if isinstance(method, ast.Attribute) and method.attr == "append":
                        try:
                            destinations.add((parse(ast.unparse(method.value)),))
                        except ValueError:
                            continue
                tables = tuple(sorted(destinations, key=repr))
        token = f"__run_{node.lineno}_{node.col_offset}__"
        if tables:
            mark = ast.parse(f"{RECORDER}.scan({token})").body[0]
            container.insert(container.index(scan), ast.copy_location(mark, scan))
        self.loops.append(site)
        self.generic_visit(node)
        self.loops.pop()
        if node.orelse:
            raise UnsupportedProgram("Loop else is outside the policy runner")
        guard = _selection_guard(node, token)
        args = f", {guard!r}, locals()" if guard else ""
        start = ast.parse(
            f"{token} = {RECORDER}.enter({site!r}, {tables!r}{args})"
        ).body[0]
        visit = ast.parse(f"{RECORDER}.visit({token}, locals())").body[0]
        stop = ast.If(ast.UnaryOp(ast.Not(), node.test), [ast.Break()], [])
        leave = ast.parse(f"{RECORDER}.leave({token}, locals())").body[0]
        node.body = _note_bindings(node.body, token, _set_twice(node.body))
        rewriter = _ReturnCheckpoints(token)
        body = [rewriter.visit(statement) for statement in node.body]
        body = [
            s for item in body for s in (item if isinstance(item, list) else [item])
        ]
        loop = ast.While(ast.Constant(True), [visit, stop, *body], [])
        result = [start, loop, leave]
        for statement in result:
            ast.copy_location(statement, node)
        return result


# Blocks whose statements belong to the enclosing part; a nested `while` is a
# part of its own, and a nested definition is not run by the loop.
_BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.Try)


def _own_statements(body: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """A loop body's statements, nested blocks included (see `_BLOCKS`)."""
    for statement in body:
        yield statement
        if isinstance(statement, _BLOCKS):
            for name in ("body", "orelse", "finalbody"):
                yield from _own_statements(getattr(statement, name, None) or [])
            for handler in getattr(statement, "handlers", None) or []:
                yield from _own_statements(handler.body)


def _assigned(statement: ast.stmt) -> list[str]:
    """Names an assignment statement sets (`a = ...`, `a, b = ...`)."""
    if not isinstance(statement, ast.Assign):
        return []
    return [
        node.id
        for target in statement.targets
        for node in ast.walk(target)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Store)
        and not node.id.startswith("__")
    ]


def _set_twice(body: list) -> set[str]:
    """Names a loop body sets in more than one statement: a pass may hold
    several values of each (a target overwritten by the new node)."""
    counts = Counter(n for s in _own_statements(body) for n in set(_assigned(s)))
    return {name for name, count in counts.items() if count > 1}


def _note_bindings(body: list, token: str, names: set[str]) -> list:
    """After every assignment to one of `names`, tell the recorder its value."""
    result = []
    for statement in body:
        if isinstance(statement, _BLOCKS):
            for name in ("body", "orelse", "finalbody"):
                block = getattr(statement, name, None)
                if block:
                    setattr(statement, name, _note_bindings(block, token, names))
            for handler in getattr(statement, "handlers", None) or []:
                handler.body = _note_bindings(handler.body, token, names)
        result.append(statement)
        for name in dict.fromkeys(n for n in _assigned(statement) if n in names):
            note = ast.parse(f"{RECORDER}.bound({token}, {name!r}, {name})").body[0]
            result.append(ast.copy_location(note, statement))
    return result


def _wrap_method(function: ast.FunctionDef) -> None:
    """Record method entry/exit with try/finally, so helpers are attributed."""
    begin = ast.parse(f"{RECORDER}.begin({function.name!r})").body[0]
    end = ast.parse(f"{RECORDER}.end()").body[0]
    docstring, body = _split_docstring(function.body)
    guarded = ast.Try(body or [ast.Pass()], [], [], [end])
    for statement in (begin, guarded, end):
        ast.copy_location(statement, function)
    function.body = [*docstring, begin, guarded]


def site_order(site: str) -> tuple[str, int]:
    """Sort key: approach.py's sites first, then each helper file's, by line."""
    *file, line, _column, _kind = site.split(":")
    return (":".join(file), int(line))


def imported_names(source: str) -> set[str]:
    """Top-level names of every absolute import anywhere in a module's source
    (`import a.b` and `from a.b import c` give `a`), including imports inside
    functions."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def local_modules(path) -> dict[str, str]:
    """The policy's own helper modules: name -> source.

    These are the `.py` files next to the policy that it imports, directly or
    through another of them (approach.py -> planner.py -> geometry.py). The
    evaluation puts the policy's folder first on the import path, so a sibling file
    wins over an installed module of the same name. Unrelated files in the folder
    (tests, scratch scripts) are left out.
    """
    folder = path.parent
    found: dict[str, str] = {}
    todo = sorted(imported_names(path.read_text(encoding="utf-8")))
    while todo:
        name = todo.pop()
        if name in found:
            continue
        if (folder / name / "__init__.py").exists():
            raise UnsupportedProgram(
                f"The policy imports its own package {name}/; only sibling .py "
                "modules are supported"
            )
        helper = folder / f"{name}.py"
        if not helper.exists() or helper.resolve() == path.resolve():
            continue
        found[name] = helper.read_text(encoding="utf-8")
        todo.extend(sorted(imported_names(found[name]) - set(found)))
    return found


@dataclass
class HelperModule:
    """One of the policy's own helper modules, compiled like approach.py."""

    name: str
    source: str
    plain: Any
    code: Any
    sites: dict[str, dict]


def _check_reserved(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("__m8"):
            raise UnsupportedProgram("Reserved identifier")


def _random_state() -> tuple:
    return random.getstate(), np.random.get_state()


@contextmanager
def _isolated_randomness(*, seed=None, state=None):
    """Keep policy trials and analyzer probes out of each other's random streams."""
    previous = _random_state()
    try:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % 2**32)
        elif state is not None:
            random.setstate(state[0])
            np.random.set_state(state[1])
        yield
    finally:
        random.setstate(previous[0])
        np.random.set_state(previous[1])


class PolicyProgram:
    """Plain and instrumented compilations of one trusted policy module.

    `modules` are the policy's own helper modules (name -> source, see
    `local_modules`). They are instrumented like approach.py, so a search written in
    planner.py is recorded and checked the same way; their sites are named after
    their file (planner.py:12:8:While).
    """

    def __init__(
        self,
        source: str,
        class_name: str = "GeneratedApproach",
        modules: dict[str, str] | None = None,
        *,
        loop_patch: Callable | None = None,
    ) -> None:
        self.source = source
        self.class_name = class_name
        modules = dict(sorted((modules or {}).items()))
        digest = hashlib.sha256(source.encode())
        # A single-file policy keeps the digest of its source alone.
        for name, text in modules.items():
            digest.update(f"\0{name}.py\0{text}".encode())
        self.digest = digest.hexdigest()
        tree = ast.parse(source)
        classes = [
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
        ]
        if len(classes) != 1:
            raise UnsupportedProgram(f"Expected one class named {class_name}")
        _check_reserved(tree)
        self.plain = compile(tree, FILENAME, "exec")
        transformed = copy.deepcopy(tree)
        transformer = _Transformer(source, import_aliases(tree), loop_patch=loop_patch)
        transformed = transformer.visit(transformed)
        for node in transformed.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        _wrap_method(item)
        self.code = compile(ast.fix_missing_locations(transformed), FILENAME, "exec")
        self.sites = transformer.sites
        self.modules: dict[str, HelperModule] = {}
        for name, text in modules.items():
            helper_tree = ast.parse(text)
            _check_reserved(helper_tree)
            helper = _Transformer(
                text, import_aliases(helper_tree), f"{name}.py", loop_patch
            )
            instrumented = helper.visit(copy.deepcopy(helper_tree))
            filename = helper_filename(name)
            self.modules[name] = HelperModule(
                name,
                text,
                compile(helper_tree, filename, "exec"),
                compile(ast.fix_missing_locations(instrumented), filename, "exec"),
                helper.sites,
            )
            self.sites.update(helper.sites)
        self.recorder = Recorder()
        self.clock = FakeClock()
        self.probe_random_state: tuple | None = None

    def _importer(self, instrumented: bool, namespaces: list[dict]) -> dict[str, Any]:
        """`import planner` gets a fresh copy of the policy's own planner.py (plain or
        instrumented, like approach.py), loaded once per episode; `import time` gets
        the simulated clock; anything else is a normal import."""
        loaded: dict[str, types.ModuleType] = {}
        clock_import = self.clock.importer(builtins.__import__)
        policy_builtins: dict[str, Any] = {}

        def load(name: str) -> types.ModuleType:
            module = loaded.get(name)
            if module is None:
                helper = self.modules[name]
                module = types.ModuleType(name)
                module.__dict__.update(
                    {
                        "__name__": f"{POLICY_MODULE}.{name}",
                        "__file__": helper_filename(name),
                        "__builtins__": policy_builtins,
                        RECORDER: self.recorder,
                    }
                )
                # Registered before it runs, so circular imports see it (as Python).
                loaded[name] = module
                namespaces.append(module.__dict__)
                exec(  # pylint: disable=exec-used
                    helper.code if instrumented else helper.plain, module.__dict__
                )
            return module

        def policy_import(name, globals=None, locals=None, fromlist=(), level=0):
            # pylint: disable=redefined-builtin
            if level == 0 and name in self.modules:
                return load(name)
            return clock_import(name, globals, locals, fromlist, level)

        policy_builtins.update({**builtins.__dict__, "__import__": policy_import})
        return policy_builtins

    def policy_class(self, instrumented: bool = True) -> type:
        """Execute the module in fresh globals and return the policy class."""
        namespaces: list[dict] = []
        namespace: dict[str, Any] = {
            "__name__": POLICY_MODULE,
            "__file__": FILENAME,
            "__builtins__": self._importer(instrumented, namespaces),
            RECORDER: self.recorder,
        }
        namespaces.insert(0, namespace)
        if instrumented:
            # Live list: helper modules imported later (inside a method) join it.
            self.recorder.random.namespaces = namespaces
        exec(  # pylint: disable=exec-used
            self.code if instrumented else self.plain, namespace
        )
        return namespace[self.class_name]

    def call(self, policy, method: str, args: tuple, session: Session):
        """Invoke one harness method under a session; always restore the stack."""
        self.recorder.sessions.append(session)
        resumed = self.clock.now
        if session.clock is not None:
            self.clock.now = session.clock
        try:
            if session.clock is not None and len(args) > 1:
                # A reset probe can mutate its info dictionary.
                args = (args[0], *copy.deepcopy(args[1:]))
            streams = (
                _isolated_randomness(state=self.probe_random_state)
                if session.clock is not None and self.probe_random_state is not None
                else nullcontext()
            )
            with streams:
                return getattr(policy, method)(*args)
        finally:
            self.recorder.sessions.pop()
            if session.clock is not None:
                # A re-execution never moves the episode's own clock.
                self.clock.now = resumed


def plan_points(value, dimensions=(2, 3)) -> tuple | None:
    """Normalize waypoint coordinates of an allowed size, preserving an empty cache."""
    if type(value) not in (list, tuple):
        return None
    points: list[tuple] = []
    for item in value:
        try:
            if len(item) not in dimensions or (points and len(item) != len(points[0])):
                return None
            points.append(tuple(float(v) for v in item))
        except (TypeError, ValueError):
            return None
    return tuple(points)


def plan_attributes(policy) -> dict[str, tuple]:
    """The instance attributes that hold waypoint sequences."""
    return {
        name: points
        for name, value in vars(policy).items()
        if (points := plan_points(value)) is not None
    }


@contextmanager
def intercept_plan_write(policy, attribute: str, replace: Callable) -> Iterator[None]:
    """Substitute one cache's writes before consumption in a fresh replay class."""
    cls: Any = type(policy)
    setter = cls.__setattr__
    own = cls.__dict__.get("__setattr__")

    def write(instance, name, value) -> None:
        if instance is policy and name == attribute:
            value = replace(value)
        setter(instance, name, value)

    cls.__setattr__ = write
    try:
        yield
    finally:
        if own is None:
            del cls.__setattr__
        else:
            cls.__setattr__ = own


@dataclass
class CallRecord:
    """One harness call: initialization `reset` (index 0) or `get_action`."""

    index: int
    method: str
    runs: list[RunRecord]
    plans_before: dict[str, tuple]
    plans_after: dict[str, tuple]
    action: tuple[float, ...] | None = None
    # The fake clock's reading when the call started.
    clock: float = FakeClock.START


@dataclass
class EpisodeTrace:
    """All calls of one closed-loop episode, in order."""

    case: tuple
    calls: list[CallRecord]
    solved: bool
    steps: int


def action_tuple(action) -> tuple[float, ...]:
    """Portable, comparable copy of an action vector."""
    return tuple(float(v) for v in list(action))


def run_episode(
    program: PolicyProgram,
    domain,
    case: tuple,
    after_call: Callable | None = None,
    instrumented: bool = True,
    capture: bool = True,
    after_state: Callable | None = None,
    before_call: Callable | None = None,
    override_call: tuple[int, Callable] | None = None,
) -> EpisodeTrace:
    """Run one episode; callback receives pre-call copies and the live post-state.

    With `capture=False` the instrumented policy only counts runs per part.
    before_call sees the input while the simulator is at that state. after_state
    sees reset and each primitive successor, including the terminal observation.
    """
    with _isolated_randomness(seed=int(case[1])):
        return _run_episode(
            program,
            domain,
            case,
            after_call,
            instrumented,
            capture,
            after_state,
            before_call,
            override_call,
        )


def _run_episode(
    program,
    domain,
    case,
    after_call,
    instrumented,
    capture,
    after_state,
    before_call,
    override_call,
) -> EpisodeTrace:
    state, info = domain.reset(case)
    if after_state is not None:
        after_state(state, None)
    program.clock.reset()
    policy = program.policy_class(instrumented)(
        domain.action_space, domain.observation_space, {}
    )
    calls: list[CallRecord] = []

    def invoke(index: int, method: str, args: tuple):
        if before_call is not None:
            before_call(args[0])
        before = (
            (copy.deepcopy(policy), domain.copy_state(args[0]), copy.deepcopy(args[1:]))
            if after_call is not None
            else None
        )
        session = Session(capture=instrumented and capture)
        call_streams = _random_state() if after_call is not None else None
        plans_before = plan_attributes(policy)
        started = program.clock.now
        if override_call is not None and index == override_call[0]:
            result = override_call[1](policy, method, args, session)
        else:
            result = program.call(policy, method, args, session)
        record = CallRecord(
            index,
            method,
            session.runs,
            plans_before,
            plan_attributes(policy),
            None if result is None else action_tuple(result),
            started,
        )
        # Matching waypoint values can corroborate coordinates even for an
        # independently built path. Plan attribution separately checks object identity.
        for run in session.runs:
            if run.capture.projected_paths:
                run.capture.projected_paths = [
                    dataclasses.replace(path, attribute=name)
                    for path in run.capture.projected_paths
                    for name, route in record.plans_after.items()
                    if path.stored_in(route, require_identity=False)
                ]
        calls.append(record)
        if after_call is not None:
            assert before is not None
            previous_streams = program.probe_random_state
            program.probe_random_state = call_streams
            try:
                with _isolated_randomness():
                    after_call(record, *before, policy)
            finally:
                program.probe_random_state = previous_streams
        return result

    invoke(0, "reset", (state, info))
    solved, steps = False, 0
    for index in range(1, domain.max_steps(case) + 1):
        action = invoke(index, "get_action", (state,))
        state, terminated, truncated = domain.step(action)
        if after_state is not None:
            after_state(state, calls[-1].action)
        steps = index
        if terminated or truncated:
            solved = bool(terminated)
            break
    return EpisodeTrace(case, calls, solved, steps)


def observe_episode(
    program: PolicyProgram, domain, case: tuple, *, after_call=None
) -> EpisodeTrace:
    """Instrumented episode, checked against the genuinely uninstrumented policy."""
    reference = run_episode(program, domain, case, instrumented=False)
    observed = run_episode(program, domain, case, after_call=after_call)
    if [c.action for c in reference.calls] != [c.action for c in observed.calls]:
        raise AssertionError("Observation changed the policy's actions")
    return observed
