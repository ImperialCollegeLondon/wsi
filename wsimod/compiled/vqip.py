"""VQIP operations on arrays, reproducing `wsimod.core.core.WSIObj` exactly.

Every function takes a static `VQIPLayout` first, then arrays whose last axis
is the VQIP (see `layout.py`). All leading axes broadcast, so the same code
works for one VQIP, a vector of stores, or a batch of parameter sets.

Each operation performs the same floating-point operations in the same order
as its WSIMOD counterpart, so results agree to the last bit for valid inputs.
The one exception: XLA on CPU flushes subnormal numbers (magnitude below
about 2.2e-308) to zero, which WSIMOD doesn't (deviation D7).
Divisions are guarded with the "double where" pattern so that gradients stay
finite at zero volume.

Only the operations used by the supported components are provided. The
concentration-based variants (`*_c`) and `blend_vqip` aren't used by any of
them.
"""

import jax.numpy as jnp

from .layout import VQIPLayout


def _safe_div(num, den, positive):
    """num / den where `positive`, else 0, with finite gradients everywhere."""
    den_safe = jnp.where(positive, den, 1.0)
    return jnp.where(positive, num / den_safe, 0.0)


def empty(layout: VQIPLayout, shape=()):
    """All-zero VQIP(s). `WSIObj.empty_vqip`."""
    return jnp.zeros(tuple(shape) + (layout.size,))


def sum_(layout: VQIPLayout, t1, t2):
    """`WSIObj.sum_vqip`.

    Volume and additive masses add. Non-additive concentrations are blended
    by volume if the total volume is positive, otherwise t1's are kept.
    """
    t1, t2 = jnp.broadcast_arrays(jnp.asarray(t1), jnp.asarray(t2))
    vol = t1[..., 0] + t2[..., 0]
    add = t1[..., layout.add] + t2[..., layout.add]
    positive = (vol > 0)[..., None]
    v1 = t1[..., :1]
    v2 = t2[..., :1]
    blended = _safe_div(
        t2[..., layout.na] * v2 + t1[..., layout.na] * v1, vol[..., None], positive
    )
    na = jnp.where(positive, blended, t1[..., layout.na])
    return jnp.concatenate([vol[..., None], add, na], axis=-1)


def extract(layout: VQIPLayout, t1, t2):
    """`WSIObj.extract_vqip`: subtract volume and additive masses of t2 from t1.

    Non-additive concentrations are t1's.
    """
    t1, t2 = jnp.broadcast_arrays(jnp.asarray(t1), jnp.asarray(t2))
    c = layout.conserved
    return t1.at[..., c].add(-t2[..., c])


def v_change(layout: VQIPLayout, t, v):
    """`WSIObj.v_change_vqip`: the VQIP with volume v at t's concentrations.

    If t has positive volume, volume and additive masses are scaled by
    v / volume (volume becomes `volume * (v / volume)`, as in WSIMOD).
    Otherwise the volume is set to v and masses are left unchanged.
    Non-additive concentrations are unchanged.
    """
    t = jnp.asarray(t)
    v = jnp.asarray(v, dtype=t.dtype)
    t, v_b = jnp.broadcast_arrays(t, v[..., None])
    v = v_b[..., 0]
    vol = t[..., 0]
    positive = vol > 0
    ratio = _safe_div(v, vol, positive)
    scaled_vol = jnp.where(positive, vol * ratio, v)
    scaled_add = jnp.where(
        positive[..., None], t[..., layout.add] * ratio[..., None], t[..., layout.add]
    )
    return jnp.concatenate(
        [scaled_vol[..., None], scaled_add, t[..., layout.na]], axis=-1
    )


def v_distill(layout: VQIPLayout, t, v):
    """`WSIObj.v_distill_vqip`: remove volume v, leaving everything else."""
    t = jnp.asarray(t)
    v = jnp.asarray(v, dtype=t.dtype)
    return t.at[..., 0].add(-v)


def ds(layout: VQIPLayout, t, t_):
    """`WSIObj.ds_vqip`: change in volume and additive masses (others 0)."""
    t, t_ = jnp.broadcast_arrays(jnp.asarray(t), jnp.asarray(t_))
    c = layout.conserved
    out = jnp.zeros_like(t)
    return out.at[..., c].set(t[..., c] - t_[..., c])


def concentration_to_total(layout: VQIPLayout, c):
    """`WSIObj.concentration_to_total`: additive concentrations to masses."""
    c = jnp.asarray(c)
    return c.at[..., layout.add].multiply(c[..., :1])


def total_to_concentration(layout: VQIPLayout, t):
    """`WSIObj.total_to_concentration`: additive masses to concentrations.

    WSIMOD raises ZeroDivisionError at zero volume. Here additive entries
    become 0 at zero volume instead.
    """
    t = jnp.asarray(t)
    positive = (t[..., :1] > 0) | (t[..., :1] < 0)
    return t.at[..., layout.add].set(
        _safe_div(t[..., layout.add], t[..., :1], positive)
    )


def compare(layout: VQIPLayout, t1, t2, accuracy):
    """`WSIObj.compare_vqip`: True where every entry differs by <= accuracy."""
    t1, t2 = jnp.asarray(t1), jnp.asarray(t2)
    return jnp.all(jnp.abs(t1 - t2) <= accuracy, axis=-1)
