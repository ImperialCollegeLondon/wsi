"""Derived values and mirrors behave exactly as WSIMOD computes them.

Two checks of the `derived` formulas and `mirrors` in specs.py:

1. On a freshly built model, every formula reproduces the value WSIMOD
   computed at construction.
2. Changing one parameter through `capture.restore` gives the same derived
   values and mirrors as WSIMOD's own `apply_overrides`, for every parameter
   that a formula or mirror reads.
"""

import copy

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.compiled.conftest import reset_constants  # noqa: E402
from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import build_model  # noqa: E402
from wsimod.compiled import capture, registry  # noqa: E402
from wsimod.compiled.layout import VQIPLayout  # noqa: E402
from wsimod.core import constants  # noqa: E402

# Parameters whose apply_overrides key differs from the attribute name.
OVERRIDE_NAMES = {
    "soil_depth": "depth",  # PerviousSurface: physical depth
    "_percent_solids": "percent_solids",
    "_liquor_multiplier": "liquor_multiplier",
}


@pytest.fixture(autouse=True)
def restore_pollutants():
    yield
    constants.set_default_pollutants()


def assert_same(a, b, what):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), what
        for k in a:
            assert_same(a[k], b[k], f"{what}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), what
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{what}[{i}]")
    else:
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=0, err_msg=what)


def object_lookup(obj, spec, reads=None):
    def lookup(name):
        if reads is not None:
            reads.add(name)
        if name in spec.virtual:
            return spec.virtual[name][1](obj)
        return getattr(obj, name)

    return lookup


def current_value(obj, target):
    if isinstance(target, tuple):
        return getattr(obj, target[0])[target[1]]
    if "." in target:
        child, attr = target.split(".")
        return getattr(getattr(obj, child), attr)
    return getattr(obj, target)


def check_construction(model):
    checked = 0
    for path, obj in capture.walk(model):
        spec = registry.spec_for(obj)
        derived = registry.evaluate_derived(spec, object_lookup(obj, spec))
        for target, value in derived.items():
            assert_same(value, current_value(obj, target), f"{path} {target}")
            checked += 1
    assert checked > 0


def test_derived_match_construction_small():
    check_construction(build_model())


@pytest.mark.large
def test_derived_match_construction_large():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
    check_construction(model)


def formula_inputs(model):
    """(object path, parameter) pairs read by some derived formula or mirror."""
    pairs = []
    for path, obj in capture.walk(model):
        spec = registry.spec_for(obj)
        reads = set()
        registry.evaluate_derived(spec, object_lookup(obj, spec, reads))
        pairs += [(path, name) for name in sorted(reads) if name in spec.all_params]
        for source in spec.mirrors.values():
            child, attr = source.split(".")
            pairs.append(((*path, child), attr))
    return sorted(set(pairs), key=str)


def perturb(value):
    if isinstance(value, dict):
        key = next(iter(value))
        return key, perturb(value[key])[1]
    if isinstance(value, bool):
        return None, not value
    if isinstance(value, int):
        return None, value + 10
    return None, value * 1.1 + 0.01


def objects_by_path(model):
    return dict(capture.walk(model))


def compared_attributes(obj):
    spec = registry.spec_for(obj)
    names = list(spec.params) + list(spec.mirrors)
    names += [t[0] if isinstance(t, tuple) else t for t in spec.derived]
    names = [n for n in names if "." not in n]  # checked on the child itself
    return sorted(set(names))


SMALL_INPUTS = formula_inputs(build_model())
reset_constants()  # building the model at collection time set the pollutants


@pytest.mark.parametrize("opath,name", SMALL_INPUTS, ids=str)
def test_restore_matches_apply_overrides(opath, name):
    layout = VQIPLayout.from_constants()

    # Path A: change the parameter through capture/restore.
    a = build_model()
    values, meta = capture.capture(a, layout, "params")
    obj_a = objects_by_path(a)[opath]
    spec = registry.spec_for(obj_a)
    original = (
        spec.virtual[name][1](obj_a) if name in spec.virtual else getattr(obj_a, name)
    )
    key, new = perturb(original)
    array = values[(*opath, name)].copy()
    if key is None:
        array[...] = float(new)
    else:
        array[meta[(*opath, name)].keys.index(key)] = new
    values[(*opath, name)] = array
    capture.restore(a, values, meta, layout)

    # Path B: WSIMOD's apply_overrides, on the parent if this is a mirror.
    b = build_model()
    objs_b = objects_by_path(b)
    target_path, override = opath, OVERRIDE_NAMES.get(name, name)
    parent_path = opath[:-1]
    if parent_path in objs_b:
        mirrors = registry.spec_for(objs_b[parent_path]).mirrors
        for attr, source in mirrors.items():
            if source == f"{opath[-1]}.{name}":
                target_path, override = parent_path, attr
    value = new if key is None else {key: new}
    target = objs_b[target_path]
    # Some parameter dicts are mutable defaults shared by every instance
    # (NutrientPool; see docs/design/wsimod-bugs.md), and apply_overrides
    # updates them in place. Give this object its own copies so the override
    # can't leak into models built later in the test session.
    for attr, val in vars(target).items():
        if isinstance(val, dict) and attr in registry.spec_for(target).params:
            setattr(target, attr, copy.deepcopy(val))
    target.apply_overrides({override: value})

    objs_a = objects_by_path(a)
    for path in {opath, target_path}:
        for attr in compared_attributes(objs_a[path]):
            assert_same(
                getattr(objs_a[path], attr),
                getattr(objs_b[path], attr),
                f"{path} {attr}",
            )
