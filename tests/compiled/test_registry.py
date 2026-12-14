"""Every attribute of every supported object is classified by its spec.

Runs on live objects of the reference models (after a few timesteps, so
lazily created attributes exist). A failure lists the attributes a spec
doesn't account for, so a WSIMOD change that adds state can't slip through.
"""

import collections

import pytest

pytest.importorskip("jax")

from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import build_model  # noqa: E402
from wsimod.compiled import registry  # noqa: E402
from wsimod.core import constants  # noqa: E402


@pytest.fixture(autouse=True)
def restore_pollutants():
    yield
    constants.set_default_pollutants()


def wsimod_objects(model):
    """Every WSIMOD object reachable from the model's nodes and arcs."""
    seen = {}
    stack = list(model.nodes.values()) + list(model.arcs.values())
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen[id(obj)] = obj
        if not registry.is_supported(obj):
            continue
        for name in registry.spec_for(obj).children:
            child = getattr(obj, name, None)
            items = child if isinstance(child, (list, tuple)) else [child]
            stack.extend(x for x in items if x is not None)
    return list(seen.values())


def check_model(model):
    unsupported = collections.Counter()
    problems = {}
    for obj in wsimod_objects(model):
        if not registry.is_supported(obj):
            unsupported[type(obj).__qualname__] += 1
            continue
        for label, attrs in (
            ("unclassified", registry.unclassified(obj)),
            ("missing", registry.declared_but_missing(obj)),
        ):
            if attrs:
                problems.setdefault((type(obj).__qualname__, label), set()).update(
                    attrs
                )
    return unsupported, problems


def report(unsupported, problems):
    lines = [f"unsupported: {dict(unsupported)}"] if unsupported else []
    lines += [
        f"{cls}: {label} {sorted(attrs)}" for (cls, label), attrs in problems.items()
    ]
    return "\n".join(lines)


def test_small_model_fully_classified():
    model = build_model()
    model.run(dates=model.dates[:3], verbose=False)
    unsupported, problems = check_model(model)
    assert not unsupported and not problems, report(unsupported, problems)


@pytest.mark.large
def test_large_model_fully_classified():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
    model.run(dates=model.dates[:2], verbose=False)
    unsupported, problems = check_model(model)
    assert not unsupported and not problems, report(unsupported, problems)


def test_exact_types_only():
    from wsimod.nodes.tanks import Tank

    class MyTank(Tank):
        pass

    assert registry.is_supported(Tank())
    assert not registry.is_supported(MyTank())


def test_spec_rejects_double_classification():
    with pytest.raises(ValueError):
        registry.Spec(state={"x": registry.FLOAT}, trackers=("x",))
