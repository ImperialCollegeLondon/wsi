"""Captured state is complete and restores exactly.

The key test: run a model for a while, capture its state, restore it into a
freshly built copy of the model, then continue both. If any attribute that
carries information between timesteps were missed (or misclassified as a
tracker), the two continuations would diverge.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax")

from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import (
    RUN_KWARGS,
    build_model,
)  # noqa: E402
from wsimod.compiled import capture  # noqa: E402
from wsimod.compiled.layout import VQIPLayout  # noqa: E402
from wsimod.core import constants  # noqa: E402


@pytest.fixture(autouse=True)
def restore_pollutants():
    yield
    constants.set_default_pollutants()


def run_frames(model, dates, **kwargs):
    flows, tanks, _, surfaces = model.run(dates=dates, **kwargs)
    return [pd.DataFrame(x) for x in (flows, tanks, surfaces)]


def assert_identical(frames_a, frames_b):
    for a, b in zip(frames_a, frames_b):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def continuation_check(build, run_kwargs, warmup, horizon):
    """Run `warmup` steps, capture, restore into a fresh model, continue both."""
    original = build()
    dates = list(original.dates)
    original.run(dates=dates[:warmup], **run_kwargs)
    layout = VQIPLayout.from_constants()
    values, meta = capture.capture(original, layout, "state")

    fresh = build()
    capture.restore(fresh, values, meta, layout)

    later = dates[warmup : warmup + horizon]
    assert_identical(
        run_frames(original, later, **run_kwargs),
        run_frames(fresh, later, **run_kwargs),
    )


def test_continuation_small_model():
    continuation_check(build_model, RUN_KWARGS, warmup=200, horizon=200)


@pytest.mark.large
def test_continuation_large_model():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        continuation_check(
            lambda: large_model.load_large_model(path),
            large_model.RUN_KWARGS,
            warmup=10,
            horizon=10,
        )


def test_capture_restore_round_trip_values():
    """capture -> restore -> capture gives identical arrays and metadata."""
    model = build_model()
    model.run(dates=model.dates[:50], verbose=False)
    layout = VQIPLayout.from_constants()
    for category in ("state", "params"):
        values, meta = capture.capture(model, layout, category)
        fresh = build_model()
        capture.restore(fresh, values, meta, layout)
        values2, meta2 = capture.capture(fresh, layout, category)
        assert meta2 == meta
        assert values2.keys() == values.keys()
        for path in values:
            np.testing.assert_array_equal(
                values2[path], values[path], err_msg=str(path)
            )


def test_params_restore_changes_behaviour():
    """Restoring a modified parameter has the same effect as setting it."""
    layout = VQIPLayout.from_constants()
    base = build_model()
    values, meta = capture.capture(base, layout, "params")
    path = ("arcs", "river_to_reservoir", "capacity")
    assert path in values
    values = dict(values)
    values[path] = values[path] * 0.5

    a = build_model()
    capture.restore(a, values, meta, layout)
    b = build_model()
    b.arcs["river_to_reservoir"].capacity *= 0.5
    dates = a.dates[:100]
    assert_identical(
        run_frames(a, dates, **RUN_KWARGS), run_frames(b, dates, **RUN_KWARGS)
    )


def test_unsupported_objects_are_listed():
    from wsimod.nodes.tanks import Tank

    class CustomTank(Tank):
        pass

    model = build_model()
    model.nodes["reservoir"].tank.__class__ = CustomTank
    layout = VQIPLayout.from_constants()
    with pytest.raises(capture.UnsupportedError, match="reservoir/tank: CustomTank"):
        capture.capture(model, layout)
