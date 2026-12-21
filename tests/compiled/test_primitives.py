"""Primitives conserve mass by construction, with and without smoothing."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
hypothesis = pytest.importorskip("hypothesis")

import jax.numpy as jnp  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from wsimod.compiled import primitives as pr  # noqa: E402
from wsimod.compiled import smooth  # noqa: E402
from wsimod.compiled import vqip as vq  # noqa: E402
from wsimod.compiled.layout import VQIPLayout  # noqa: E402

LAYOUT = VQIPLayout.from_pollutants(["phosphate", "ammonia", "solids", "temperature"])
N_STORES = 4
N_TAGS = 2
SETTINGS = settings(max_examples=100, deadline=None)


def random_stores(rng):
    S = np.zeros((N_STORES, LAYOUT.size))
    S[:, 0] = rng.choice([0.0, 1.0, 1e3, 1e6], N_STORES) * rng.random(N_STORES)
    S[:, LAYOUT.add] = rng.random((N_STORES, len(LAYOUT.additive))) * S[:, :1] * 1e-3
    S[:, LAYOUT.na] = rng.uniform(0, 25, (N_STORES, len(LAYOUT.non_additive)))
    return jnp.asarray(S)


# One step of a random "program" of primitive calls
ops = st.one_of(
    st.tuples(
        st.just("transfer"),
        st.integers(0, N_STORES - 1),
        st.integers(0, N_STORES - 1),
        st.floats(-10, 2e6, allow_subnormal=False),
    ),
    st.tuples(
        st.just("in"),
        st.integers(0, N_STORES - 1),
        st.integers(0, N_TAGS - 1),
        st.floats(0, 1e5, allow_subnormal=False),
    ),
    st.tuples(
        st.just("out"),
        st.integers(0, N_STORES - 1),
        st.integers(0, N_TAGS - 1),
        st.floats(-10, 2e6, allow_subnormal=False),
    ),
    st.tuples(
        st.just("evap"),
        st.integers(0, N_STORES - 1),
        st.integers(0, N_TAGS - 1),
        st.floats(-10, 2e6, allow_subnormal=False),
    ),
    st.tuples(
        st.just("transform"),
        st.integers(0, N_STORES - 1),
        st.integers(0, N_TAGS - 1),
        st.floats(-1e3, 1e3, allow_subnormal=False),
    ),
)


def run_program(S, program, tau):
    ledger = pr.empty_ledger(LAYOUT, N_TAGS, N_TAGS, N_TAGS)
    for op in program:
        kind, a, b, x = op
        if kind == "transfer":
            if a == b:
                continue
            S, _ = pr.transfer(LAYOUT, S, a, b, x, tau=tau)
        elif kind == "in":
            inflow = jnp.array([x, x * 1e-4, x * 2e-4, 0.0, 11.0])
            S, ledger = pr.boundary_in(LAYOUT, S, ledger, a, inflow, b)
        elif kind == "out":
            S, ledger, _ = pr.boundary_out(LAYOUT, S, ledger, a, x, b, tau=tau)
        elif kind == "evap":
            S, ledger, _ = pr.evaporate(LAYOUT, S, ledger, a, x, b, tau=tau)
        elif kind == "transform":
            delta = jnp.array([x * 1e-3, -abs(x) * 1e-3, x * 1e-4])
            S, ledger, _ = pr.transform(LAYOUT, S, ledger, a, delta, b)
    return S, ledger


@pytest.mark.parametrize("tau", [0.0, 1.0])
@given(st.lists(ops, max_size=25), st.integers(0, 2**32 - 1))
@SETTINGS
def test_conservation_and_non_negativity(tau, program, seed):
    S0 = random_stores(np.random.default_rng(seed))
    S1, ledger = run_program(S0, program, tau)

    residual = np.asarray(pr.balance_residual(LAYOUT, S0, S1, ledger))
    # Rounding scales with the largest amount handled, which can be a flow
    # through the stores much larger than what they hold at either end
    # (e.g. 32768 in then 32767 out of a store holding about 1).
    scale = max(
        1.0,
        float(np.abs(np.asarray(S0[:, LAYOUT.conserved])).sum()),
        float(np.abs(np.asarray(S1[:, LAYOUT.conserved])).sum()),
        *(float(np.abs(np.asarray(x)).sum()) for x in ledger),
    )
    assert np.all(np.abs(residual) <= 1e-12 * scale), residual

    conserved = np.asarray(S1[:, LAYOUT.conserved])
    assert np.all(conserved >= -1e-12 * scale), conserved


def test_transfer_matches_wsimod_pull_then_push():
    """transfer == v_change from the source, extract, then sum into dest."""
    S = random_stores(np.random.default_rng(0)).at[0, 0].set(500.0)
    S1, moved = pr.transfer(LAYOUT, S, 0, 2, 120.0)
    expected_moved = vq.v_change(LAYOUT, S[0], 120.0)
    np.testing.assert_array_equal(moved, expected_moved)
    np.testing.assert_array_equal(S1[0], vq.extract(LAYOUT, S[0], expected_moved))
    np.testing.assert_array_equal(S1[2], vq.sum_(LAYOUT, S[2], expected_moved))
    untouched = jnp.array([1, 3])
    np.testing.assert_array_equal(S1[untouched], S[untouched])


def test_transfer_limited_to_available():
    S = random_stores(np.random.default_rng(1)).at[1, 0].set(50.0)
    S1, moved = pr.transfer(LAYOUT, S, 1, 3, 1e9)
    assert float(moved[0]) == 50.0
    assert float(S1[1, 0]) == 0.0
    _, none = pr.transfer(LAYOUT, S, 1, 3, -5.0)
    assert float(none[0]) == 0.0


def test_transfer_rejects_self():
    S = random_stores(np.random.default_rng(2))
    with pytest.raises(ValueError):
        pr.transfer(LAYOUT, S, 1, 1, 1.0)


def test_evaporate_keeps_pollutants():
    S = random_stores(np.random.default_rng(3)).at[0, 0].set(100.0)
    ledger = pr.empty_ledger(LAYOUT, 1, 1, 1)
    S1, ledger, amount = pr.evaporate(LAYOUT, S, ledger, 0, 30.0, 0)
    assert float(amount) == 30.0
    np.testing.assert_array_equal(S1[0, 1:], S[0, 1:])
    assert float(S1[0, 0]) == 70.0
    assert float(ledger.outflow[0, 0]) == 30.0


def test_transform_cannot_remove_more_than_present():
    S = (
        random_stores(np.random.default_rng(4))
        .at[2, LAYOUT.add]
        .set(jnp.array([1.0, 2.0, 3.0]))
    )
    ledger = pr.empty_ledger(LAYOUT, 1, 1, 1)
    S1, ledger, applied = pr.transform(
        LAYOUT, S, ledger, 2, jnp.array([-5.0, 1.0, -1.0]), 0
    )
    np.testing.assert_array_equal(applied, [-1.0, 1.0, -1.0])
    np.testing.assert_array_equal(S1[2, LAYOUT.add], [0.0, 3.0, 2.0])


def test_primitives_batch_over_leading_axes():
    """The same calls work on a batch of stores (e.g. parameter sets)."""
    rng = np.random.default_rng(5)
    batch = jnp.stack([random_stores(rng) for _ in range(3)])
    requests = jnp.array([10.0, 1e9, 0.0])
    S1, moved = pr.transfer(LAYOUT, batch, 0, 1, requests)
    for i in range(3):
        Si, mi = pr.transfer(LAYOUT, batch[i], 0, 1, requests[i])
        np.testing.assert_array_equal(S1[i], Si)
        np.testing.assert_array_equal(moved[i], mi)


def test_jit_and_grad_through_primitives():
    S0 = random_stores(np.random.default_rng(6)).at[0, 0].set(100.0)

    def outflow(request, tau):
        S, _ = pr.transfer(LAYOUT, S0, 0, 1, request, tau=tau)
        ledger = pr.empty_ledger(LAYOUT, 1, 1, 1)
        S, ledger, removed = pr.boundary_out(
            LAYOUT, S, ledger, 1, 0.5 * request, 0, tau=tau
        )
        return removed[0]

    f = jax.jit(outflow, static_argnums=1)
    assert np.isclose(float(f(40.0, 0.0)), outflow(40.0, 0.0))
    for tau in (0.0, 1.0):
        g = jax.grad(outflow)(40.0, tau)
        assert np.isfinite(float(g)) and float(g) > 0


@given(
    st.floats(-1e3, 1e3, allow_subnormal=False),
    st.floats(-1e3, 1e3, allow_subnormal=False),
    st.floats(0, 1e3, allow_subnormal=False),
)
@SETTINGS
def test_smooth_bounds(a, b, width):
    lo, hi = min(a, b), max(a, b)
    x = (a + b) / 2 + width - 500
    for tau in (0.0, 1e-3, 1.0, 100.0):
        assert float(smooth.minimum(a, b, tau)) <= min(a, b) + 1e-9
        assert float(smooth.maximum(a, b, tau)) >= max(a, b) - 1e-9
        c = float(smooth.clip(x, lo, hi, tau))
        assert lo <= c <= hi
    assert float(smooth.minimum(a, b, 0.0)) == min(a, b)
    assert abs(float(smooth.minimum(a, b, 1e-6)) - min(a, b)) <= 1e-6
