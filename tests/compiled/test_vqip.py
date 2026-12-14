"""Array VQIP operations reproduce wsimod.core.core.WSIObj exactly."""

import contextlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")
hypothesis = pytest.importorskip("hypothesis")

import jax.numpy as jnp  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from wsimod.compiled import vqip as vq  # noqa: E402
from wsimod.compiled.layout import VQIPLayout  # noqa: E402
from wsimod.core import constants  # noqa: E402
from wsimod.core.core import WSIObj  # noqa: E402

# Subnormal floats are excluded throughout: XLA on CPU flushes them to zero
# (deviation D7), and they never occur in real models.
DEFAULT_POLLUTANTS = [
    "do",
    "org-phosphorus",
    "phosphate",
    "ammonia",
    "solids",
    "bod",
    "cod",
    "ph",
    "temperature",
    "nitrate",
    "nitrite",
    "org-nitrogen",
]
SETTINGS = settings(max_examples=150, deadline=None)


@contextlib.contextmanager
def wsimod_constants(layout):
    """Temporarily set WSIMOD's global pollutant settings to match a layout."""
    saved = (
        constants.POLLUTANTS,
        constants.ADDITIVE_POLLUTANTS,
        constants.NON_ADDITIVE_POLLUTANTS,
    )
    constants.POLLUTANTS = list(layout.pollutants)
    constants.ADDITIVE_POLLUTANTS = list(layout.additive)
    constants.NON_ADDITIVE_POLLUTANTS = list(layout.non_additive)
    try:
        yield WSIObj()
    finally:
        (
            constants.POLLUTANTS,
            constants.ADDITIVE_POLLUTANTS,
            constants.NON_ADDITIVE_POLLUTANTS,
        ) = saved


# ----------------------------------------------------------------------------
# Strategies
# ----------------------------------------------------------------------------


@st.composite
def layouts(draw):
    pollutants = draw(
        st.lists(st.sampled_from(DEFAULT_POLLUTANTS), unique=True, max_size=12)
    )
    non_additive = (
        draw(st.lists(st.sampled_from(pollutants), unique=True)) if pollutants else []
    )
    return VQIPLayout.from_pollutants(pollutants, non_additive=non_additive)


volumes = st.one_of(
    st.just(0.0),
    st.floats(1e-12, 1e9, allow_nan=False, allow_infinity=False, allow_subnormal=False),
)

# Non-zero masses and concentrations are kept above 1e-150 in magnitude, so
# no product with a volume (>= 1e-12) underflows to a subnormal intermediate,
# which XLA flushes to zero (deviation D7). Physical values are never that
# small.
TINY = 1e-150


def _not_tiny(x):
    return 0.0 if abs(x) < TINY else x


masses = st.one_of(
    st.just(0.0),
    st.floats(0, 1e6, allow_nan=False, allow_subnormal=False).map(_not_tiny),
)
concentrations = st.floats(-50, 50, allow_nan=False, allow_subnormal=False).map(
    _not_tiny
)


@st.composite
def vqip_dicts(draw, layout):
    d = {"volume": draw(volumes)}
    d.update({p: draw(masses) for p in layout.additive})
    d.update({p: draw(concentrations) for p in layout.non_additive})
    return d


@st.composite
def layout_and_vqips(draw, n=2):
    layout = draw(layouts())
    return layout, [draw(vqip_dicts(layout)) for _ in range(n)]


def as_dict(layout, array):
    return layout.to_dict(np.asarray(array))


def assert_same(layout, got_array, expected_dict):
    """Bitwise equality with WSIMOD's dict result, entry by entry.

    Inputs are never subnormal, but an operation on normal inputs can
    produce a subnormal result, which XLA flushes to zero (deviation D7).
    """
    got = as_dict(layout, got_array)
    for name in layout.names:
        expected = expected_dict[name]
        if abs(expected) < np.finfo(float).tiny:
            expected = 0.0
        assert got[name] == expected or (
            np.isclose(got[name], expected, rtol=0, atol=0)
        ), f"{name}: {got[name]!r} != {expected_dict[name]!r}"


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------


def test_layout_order_and_slices():
    layout = VQIPLayout.from_pollutants(["temperature", "phosphate", "do", "ammonia"])
    assert layout.names == ("volume", "phosphate", "ammonia", "temperature", "do")
    assert layout.additive == ("phosphate", "ammonia")
    assert layout.non_additive == ("temperature", "do")
    assert (layout.add, layout.na, layout.conserved) == (
        slice(1, 3),
        slice(3, 5),
        slice(0, 3),
    )
    assert hash(layout) == hash(
        VQIPLayout.from_pollutants(["temperature", "phosphate", "do", "ammonia"])
    )


def test_layout_from_constants_matches_wsimod():
    layout = VQIPLayout.from_constants()
    assert set(layout.pollutants) == set(constants.POLLUTANTS)
    assert set(layout.non_additive) == set(constants.NON_ADDITIVE_POLLUTANTS)


def test_layout_rejects_bad_input():
    with pytest.raises(ValueError):
        VQIPLayout.from_pollutants(["phosphate"], non_additive=["temperature"])
    with pytest.raises(ValueError):
        VQIPLayout(additive=("phosphate",), non_additive=("phosphate",))


@given(layout_and_vqips(n=1))
@SETTINGS
def test_dict_round_trip(case):
    layout, (d,) = case
    assert layout.to_dict(layout.to_array(d)) == {k: float(v) for k, v in d.items()}


# ----------------------------------------------------------------------------
# Operations against WSIObj
# ----------------------------------------------------------------------------


@given(layout_and_vqips(n=2))
@SETTINGS
def test_sum(case):
    layout, (d1, d2) = case
    with wsimod_constants(layout) as obj:
        expected = obj.sum_vqip(d1, d2)
    got = vq.sum_(layout, layout.to_array(d1), layout.to_array(d2))
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=2))
@SETTINGS
def test_extract(case):
    layout, (d1, d2) = case
    with wsimod_constants(layout) as obj:
        expected = obj.extract_vqip(d1, d2)
    got = vq.extract(layout, layout.to_array(d1), layout.to_array(d2))
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=1), volumes)
@SETTINGS
def test_v_change(case, v):
    layout, (d,) = case
    with wsimod_constants(layout) as obj:
        expected = obj.v_change_vqip(d, v)
    got = vq.v_change(layout, layout.to_array(d), v)
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=1), volumes)
@SETTINGS
def test_v_distill(case, v):
    layout, (d,) = case
    with wsimod_constants(layout) as obj:
        expected = obj.v_distill_vqip(d, v)
    got = vq.v_distill(layout, layout.to_array(d), v)
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=2))
@SETTINGS
def test_ds(case):
    layout, (d1, d2) = case
    with wsimod_constants(layout) as obj:
        expected = obj.ds_vqip(d1, d2)
    got = vq.ds(layout, layout.to_array(d1), layout.to_array(d2))
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=1))
@SETTINGS
def test_concentration_to_total(case):
    layout, (d,) = case
    with wsimod_constants(layout) as obj:
        expected = obj.concentration_to_total(d)
    got = vq.concentration_to_total(layout, layout.to_array(d))
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=1))
@SETTINGS
def test_total_to_concentration(case):
    layout, (d,) = case
    got = vq.total_to_concentration(layout, layout.to_array(d))
    if d["volume"] == 0:
        # WSIMOD raises ZeroDivisionError; the array version returns 0.
        assert all(as_dict(layout, got)[p] == 0 for p in layout.additive)
        return
    with wsimod_constants(layout) as obj:
        expected = obj.total_to_concentration(d)
    assert_same(layout, got, expected)


@given(layout_and_vqips(n=2), st.sampled_from([0.0, 1e-11, 1e-3, 1.0]))
@SETTINGS
def test_compare(case, accuracy):
    layout, (d1, d2) = case
    saved = constants.FLOAT_ACCURACY
    constants.FLOAT_ACCURACY = accuracy
    try:
        with wsimod_constants(layout) as obj:
            expected = obj.compare_vqip(d1, d2)
            expected_self = obj.compare_vqip(d1, d1)
    finally:
        constants.FLOAT_ACCURACY = saved
    a1, a2 = layout.to_array(d1), layout.to_array(d2)
    assert bool(vq.compare(layout, a1, a2, accuracy)) == expected
    assert bool(vq.compare(layout, a1, a1, accuracy)) == expected_self


def test_empty():
    layout = VQIPLayout.from_pollutants(["phosphate", "temperature"])
    with wsimod_constants(layout) as obj:
        expected = obj.empty_vqip()
    assert_same(layout, vq.empty(layout), expected)
    assert vq.empty(layout, (4, 2)).shape == (4, 2, layout.size)


# ----------------------------------------------------------------------------
# Batching, jit and gradients
# ----------------------------------------------------------------------------


@given(layouts(), st.integers(1, 6), st.data())
@SETTINGS
def test_batched_matches_elementwise(layout, n, data):
    a = [data.draw(vqip_dicts(layout)) for _ in range(n)]
    b = [data.draw(vqip_dicts(layout)) for _ in range(n)]
    v = [data.draw(volumes) for _ in range(n)]
    A = jnp.stack([layout.to_array(x) for x in a])
    B = jnp.stack([layout.to_array(x) for x in b])
    V = jnp.asarray(v)
    for i in range(n):
        ai, bi = layout.to_array(a[i]), layout.to_array(b[i])
        np.testing.assert_array_equal(vq.sum_(layout, A, B)[i], vq.sum_(layout, ai, bi))
        np.testing.assert_array_equal(
            vq.extract(layout, A, B)[i], vq.extract(layout, ai, bi)
        )
        np.testing.assert_array_equal(
            vq.v_change(layout, A, V)[i], vq.v_change(layout, ai, v[i])
        )


def test_jit_matches_eager():
    layout = VQIPLayout.from_pollutants(["phosphate", "ammonia", "temperature"])
    t1 = jnp.array([10.0, 0.5, 0.2, 12.0])
    t2 = jnp.array([5.0, 0.1, 0.0, 20.0])

    @jax.jit
    def f(a, b):
        return vq.v_change(layout, vq.sum_(layout, a, b), 3.0)

    np.testing.assert_array_equal(
        f(t1, t2), vq.v_change(layout, vq.sum_(layout, t1, t2), 3.0)
    )


def test_gradients_finite_at_zero_volume():
    layout = VQIPLayout.from_pollutants(["phosphate", "temperature"])
    zero = jnp.array([0.0, 0.0, 15.0])

    def f(x):
        t = zero.at[0].set(x)
        s = vq.sum_(layout, t, zero)
        c = vq.v_change(layout, s, 2.0)
        return c.sum() + vq.total_to_concentration(layout, s).sum()

    g = jax.grad(f)(0.0)
    assert np.isfinite(g)
