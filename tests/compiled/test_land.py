"""Phase 3 gate: the Land kernel against WSIMOD's Land.run.

Every timestep, the kernel runs one step from the state Python had just before
`{"Land": "run"}`, with the replies Python's other nodes gave, and must reach
the state Python reached. The kernel's offers (what it pushes to sewers,
groundwater and rivers) must match what Python pushed. Differences come only
from floating-point operation order and libm (deviation D3).

The steps are independent given Python's states, so they are checked in
batches with one vmapped call. The large model's Python trace is cached in
`tests/compiled/golden/local/` (untracked); see `land_trace.cached_trace`.
"""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import build_model  # noqa: E402
from tests.compiled.land_trace import (  # noqa: E402
    GARDEN_FIELDS,
    OFFERS,
    cached_trace,
    trace_land,
)
from wsimod.compiled import frontend  # noqa: E402
from wsimod.compiled.land import (  # noqa: E402
    GROUPS,
    LandModel,
    garden_irrigation_demand,
)

RTOL = 1e-11
ATOL = 1e-13
CHUNK = 128  # timesteps per vmapped call


def assert_close(got, exp, what, ref=None, rtol=RTOL, atol=ATOL):
    """Componentwise |got - exp| <= rtol * max(|exp|, |ref|) + atol.

    Arrays have a leading time axis; the first failing entry is reported.
    """
    got, exp = np.asarray(got), np.asarray(exp)
    assert got.shape == exp.shape, (what, got.shape, exp.shape)
    scale = np.abs(exp) if ref is None else np.maximum(np.abs(exp), np.abs(ref))
    ok = np.abs(got - exp) <= rtol * scale + atol
    if not ok.all():
        bad = tuple(np.argwhere(~ok)[0])
        raise AssertionError(
            f"{what}: {(~ok).sum()} entries differ; first at (t, ...)={bad}: "
            f"got {got[bad]!r}, expected {exp[bad]!r}"
        )


def leaves(tree, prefix=""):
    for k, v in tree.items():
        if isinstance(v, dict):
            yield from leaves(v, f"{prefix}{k}/")
        else:
            yield f"{prefix}{k}", v


def get(tree, name):
    for part in name.split("/"):
        tree = tree[part]
    return tree


def check_every_step(lm, tr):
    step = lm.step_at_fn(batched=True)
    T = tr.n_steps
    assert T > 0
    for start in range(0, T, CHUNK):
        t = np.arange(start, min(start + CHUNK, T))
        before, after = tr.state("before", t), tr.state("after", t)
        state = jax.tree_util.tree_map(jnp.asarray, before)
        new, out = step(lm.params, state, jnp.asarray(t), tr.externals(t))
        where = f"steps {t[0]}-{t[-1]}"
        for name, value in leaves(new):
            assert_close(
                value, get(after, name), f"{where} {name}", ref=get(before, name)
            )
        land = out["land"]
        offered = tr.calls["runoff_offered"][t]
        np.testing.assert_array_equal(np.asarray(land["runoff_offered"]), offered)
        got = {
            "percolation_offer": land["percolation_offer"],
            "runoff_offer": np.where(offered[..., None], land["runoff_offer"], 0.0),
            "sewer_offer": out["impervious"]["sewer_offer"],
        }
        for name in OFFERS:
            assert_close(got[name], tr.calls[name][t], f"{where} {name}")


def check_garden_demand(lm, tr):
    g = tr.garden
    assert len(g["t"]) > 0, "the model's demand never checked a garden"
    gp = jax.tree_util.tree_map(lambda x: x[g["j"]], lm.params["garden"])
    gs = {k: jnp.asarray(g[k]) for k in GARDEN_FIELDS}
    got = garden_irrigation_demand(lm.index, gp, gs)
    assert_close(got, g["demand"], "garden demand")


def build(model, dates=None):
    fe = frontend.analyse(model, dates=dates)
    return LandModel.from_frontend(fe), fe.forcing.dates


@pytest.fixture(scope="module")
def small():
    model = build_model()
    lm, dates = build(model)
    return lm, trace_land(model, lm, dates)


def test_small_model_has_every_surface_class(small):
    lm, _ = small
    for (key, _), paths in zip(GROUPS, lm.index.surfaces):
        assert len(paths) > 0, key


def test_small_model_exercises_every_branch(small):
    _, tr = small
    c = tr.calls
    for name in ("sewer_reply", "percolation_reply", "runoff_reply"):
        assert (c[name][..., 0] > 0).any(), name
    assert not c["runoff_offered"].all()
    das = tr.before["growing"]["days_after_sow"]
    assert (das < 0).any() and (das > 0).any()
    assert (tr.garden["demand"] > 0).any() and (tr.garden["demand"] == 0).any()


def test_land_step_matches_python_small(small):
    check_every_step(*small)


def test_garden_irrigation_demand_matches_python_small(small):
    check_garden_demand(*small)


def test_land_free_run_small(small):
    """Run the kernel from the initial state only, adding what other nodes did
    to land between Land.run calls (garden irrigation). Errors must not grow."""
    lm, tr = small
    step = lm.step_at_fn()
    state = jax.tree_util.tree_map(jnp.asarray, tr.state("before", 0))
    worst = 0.0
    for t in range(tr.n_steps):
        if t > 0:
            delta = jax.tree_util.tree_map(
                np.subtract, tr.state("before", t), tr.state("after", t - 1)
            )
            state = jax.tree_util.tree_map(jnp.add, state, delta)
        state, _ = step(lm.params, state, t, tr.externals(t))
        for name, value in leaves(state):
            exp = get(tr.state("after", t), name)
            err = np.abs(np.asarray(value) - exp) / np.maximum(np.abs(exp), 1.0)
            worst = max(worst, float(np.max(err, initial=0.0)))
    assert worst < 1e-9, worst


@pytest.fixture(scope="module")
def large():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
    dates = model.dates[: large_model.N_STEPS]
    lm, dates = build(model, dates)
    st = large_model.LARGE_ZIP.stat()
    key = f"model_node_4100 {st.st_size} {st.st_mtime_ns}"
    return lm, cached_trace("large", model, lm, dates, key)


@pytest.mark.large
def test_land_step_matches_python_large(large):
    check_every_step(*large)


@pytest.mark.large
def test_garden_irrigation_demand_matches_python_large(large):
    check_garden_demand(*large)
