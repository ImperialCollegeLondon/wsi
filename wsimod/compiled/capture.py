"""Capture state and parameters of a WSIMOD model as arrays, and restore them.

Walks every object reachable from a model's nodes and arcs through the
`children` of its spec (see registry.py), and converts each attribute in a
spec's `state` or `params` to a NumPy array according to its kind.

Values are keyed by a stable path, e.g.

    ("nodes", "sewer", "sewer_tank", "internal_arc", "queue")
    ("nodes", "land", "surfaces", 1, "storage")
    ("arcs", "sewer_to_wwtw", "capacity")

Each captured value also has static metadata (`Meta`) holding whatever is
needed to restore it exactly but is not a number: dict keys, which queue
slots exist, whether a number was an int. Metadata is part of the compiled
structure; values are what change.

`restore` is the exact inverse of `capture`: capturing a model, restoring
into another model built the same way, and continuing both runs gives
identical results (tests/compiled/test_capture.py).
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, Tuple

import numpy as np

from . import registry
from .layout import VQIPLayout

Path = Tuple[Any, ...]


@dataclass(frozen=True)
class Meta:
    """Static information needed to restore one captured value."""

    kind: str
    keys: Tuple[Any, ...] = ()  # dict keys (QUEUE, *_DICT, TIMEAREA)
    pytype: str = "float"  # FLOAT: original Python type (float, int or bool)


class UnsupportedError(TypeError):
    """The model contains objects with no registered spec."""


# ----------------------------------------------------------------------------
# Walking the model
# ----------------------------------------------------------------------------


def walk(model) -> Iterator[Tuple[Path, Any]]:
    """Yield (path, object) for every WSIMOD object in the model.

    Raises UnsupportedError listing every unsupported object.
    """
    unsupported = []
    roots = [(("nodes", n), obj) for n, obj in model.nodes.items()]
    roots += [(("arcs", n), obj) for n, obj in model.arcs.items()]
    stack = list(reversed(roots))
    out = []
    while stack:
        path, obj = stack.pop()
        if not registry.is_supported(obj):
            unsupported.append((path, type(obj).__name__))
            continue
        out.append((path, obj))
        children = []
        for name in registry.spec_for(obj).children:
            child = getattr(obj, name)
            if isinstance(child, (list, tuple)):
                children += [((*path, name, i), c) for i, c in enumerate(child)]
            elif child is not None:
                children.append(((*path, name), child))
        stack.extend(reversed(children))
    if unsupported:
        lines = "\n".join(f"  {'/'.join(map(str, p))}: {c}" for p, c in unsupported)
        raise UnsupportedError(f"unsupported WSIMOD objects:\n{lines}")
    yield from out


# ----------------------------------------------------------------------------
# Converting single values
# ----------------------------------------------------------------------------


def _to_array(value, kind, layout: VQIPLayout):
    if kind == registry.VQIP:
        return layout.to_array(value), Meta(kind)
    if kind == registry.FLOAT:
        if isinstance(value, (bool, np.bool_)):
            pytype = "bool"
        elif isinstance(value, (int, np.integer)):
            pytype = "int"
        else:
            pytype = "float"
        return np.asarray(float(value)), Meta(kind, pytype=pytype)
    if kind == registry.OPTIONAL_COUNT:
        return np.asarray(-1.0 if value is None else float(value)), Meta(kind)
    if kind == registry.QUEUE:
        keys = tuple(sorted(value))
        n_slots = keys[-1] + 1 if keys else 0
        arr = np.zeros((n_slots, layout.size))
        for k in keys:
            arr[k] = layout.to_array(value[k])
        return arr, Meta(kind, keys=keys)
    if kind == registry.FLOAT_LIST:
        return np.array([float(v) for v in value]), Meta(kind)
    if kind == registry.NESTED_DICT:
        keys = tuple((k, sub) for k, inner in value.items() for sub in inner)
        return np.array([float(value[k][sub]) for k, sub in keys]), Meta(kind, keys)
    if kind in (registry.POLLUTANT_DICT, registry.TIMEAREA, registry.NUTRIENT):
        keys = tuple(value)
        return np.array([float(value[k]) for k in keys]), Meta(kind, keys=keys)
    raise ValueError(f"unknown kind {kind}")


def _from_array(array, meta: Meta, layout: VQIPLayout, current):
    array = np.asarray(array)
    if meta.kind == registry.VQIP:
        out = dict(current) if isinstance(current, dict) else {}
        out.update(layout.to_dict(array))
        return out
    if meta.kind == registry.FLOAT:
        return {"bool": bool, "int": int, "float": float}[meta.pytype](array)
    if meta.kind == registry.OPTIONAL_COUNT:
        return None if array < 0 else int(array)
    if meta.kind == registry.QUEUE:
        out = {}
        for k in meta.keys:
            base = current.get(k, {}) if isinstance(current, dict) else {}
            out[k] = {**base, **layout.to_dict(array[k])}
        return out
    if meta.kind == registry.FLOAT_LIST:
        return [float(v) for v in array]
    if meta.kind == registry.NESTED_DICT:
        out = {}
        for (k, sub), v in zip(meta.keys, array):
            out.setdefault(k, {})[sub] = float(v)
        return out
    if meta.kind in (registry.POLLUTANT_DICT, registry.TIMEAREA, registry.NUTRIENT):
        return {k: float(v) for k, v in zip(meta.keys, array)}
    raise ValueError(f"unknown kind {meta.kind}")


# ----------------------------------------------------------------------------
# Whole-model capture and restore
# ----------------------------------------------------------------------------


def _skipped_keys(spec, attr):
    """Dict entries of `attr` that are derived, so not captured."""
    return {t[1] for t in spec.derived if isinstance(t, tuple) and t[0] == attr}


def capture(model, layout: VQIPLayout, category: str = "state"):
    """Capture every `state` (or independent `params`) value of a model.

    For "params" this includes virtual parameters and leaves out derived
    values (including derived dict entries), so the result holds exactly the
    model's independent parameters.

    Returns:
        (values, meta): dicts keyed by path. values[path] is a NumPy array.
    """
    return capture_objects(list(walk(model)), layout, category)


def capture_objects(objects, layout: VQIPLayout, category: str = "state"):
    """`capture` restricted to `objects`, a list of (path, object) from `walk`.

    For "params", a child attribute is left out only when its parent (also in
    `objects`) derives it, so pass whole subtrees.
    """
    if category not in ("state", "params"):
        raise ValueError("category must be 'state' or 'params'")
    values: Dict[Path, np.ndarray] = {}
    meta: Dict[Path, Meta] = {}
    claimed = set()  # (child path, attr) derived by the parent
    for path, obj in objects:
        for child, attrs in registry.child_claims(registry.spec_for(obj)).items():
            claimed |= {((*path, child), a) for a in attrs}
    for path, obj in objects:
        spec = registry.spec_for(obj)
        if category == "state":
            items = [(a, k, getattr(obj, a)) for a, k in spec.state.items()]
        else:
            items = []
            for attr, kind in spec.params.items():
                if (path, attr) in claimed:
                    continue
                value = getattr(obj, attr)
                skip = _skipped_keys(spec, attr)
                if skip:
                    value = {k: v for k, v in value.items() if k not in skip}
                items.append((attr, kind, value))
            items += [(n, k, get(obj)) for n, (k, get) in spec.virtual.items()]
        for attr, kind, value in items:
            values[(*path, attr)], meta[(*path, attr)] = _to_array(value, kind, layout)
    return values, meta


def restore(model, values, meta, layout: VQIPLayout):
    """Write captured values back into a model built the same way.

    Objects that received parameters then have their derived values
    recomputed, and mirrors are rewritten from their children (as
    `apply_overrides` would). State-only restores change nothing else.
    """
    objects = dict(walk(model))
    virtual: Dict[Path, Dict[str, Any]] = {}
    with_params = set()
    for path, array in values.items():
        opath, attr = path[:-1], path[-1]
        obj = objects[opath]
        spec = registry.spec_for(obj)
        if attr in spec.virtual:
            virtual.setdefault(opath, {})[attr] = _from_array(
                array, meta[path], layout, None
            )
        else:
            value = _from_array(array, meta[path], layout, getattr(obj, attr))
            setattr(obj, attr, value)
        if attr in spec.all_params:
            with_params.add(opath)

    for opath in with_params:
        obj = objects[opath]
        spec = registry.spec_for(obj)
        given = virtual.get(opath, {})

        def lookup(name, obj=obj, spec=spec, given=given):
            if name in given:
                return given[name]
            if name in spec.virtual:
                return spec.virtual[name][1](obj)
            return getattr(obj, name)

        for target, value in registry.evaluate_derived(spec, lookup).items():
            if isinstance(target, tuple):
                getattr(obj, target[0])[target[1]] = value
            elif "." in target:
                child, attr = target.split(".")
                setattr(getattr(obj, child), attr, value)
            else:
                setattr(obj, target, value)

    # Mirrors last: their sources (child parameters) are now final.
    for opath, obj in objects.items():
        for attr, source in registry.spec_for(obj).mirrors.items():
            child_name, child_attr = source.split(".")
            child_path = (*opath, child_name)
            if child_path in with_params:
                setattr(obj, attr, getattr(getattr(obj, child_name), child_attr))
