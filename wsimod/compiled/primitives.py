"""State-changing primitives that conserve mass by construction.

The compiled model keeps every store (tank, surface, queue slot, ...) as a row
of one array `S` with shape (..., n_stores, layout.size). Kernels never write
to `S` directly. They use these primitives, which guarantee that:

- **Conservation:** volume and additive pollutant mass are only created or
  destroyed at explicitly tagged boundaries (`boundary_in`, `boundary_out`)
  and pollutant transformations (`transform`). Every such change is recorded
  in a `Ledger`, so `check_balance` can audit a run exactly.
- **Non-negativity:** a store can never be asked to give more volume than it
  holds, and a transformation can't remove more mass than is present.

Store and tag indices are static Python ints (resolved by the compiler), so
these functions trace to plain array updates.

`tau` is the optional smoothing width (see `smooth.py`). With `tau=0` (the
default) all limits are exact. With `tau>0` they are smooth for gradients,
but the conservation and non-negativity guarantees still hold exactly.
"""

from typing import NamedTuple

import jax.numpy as jnp

from . import smooth
from . import vqip as vq
from .layout import VQIPLayout


class Ledger(NamedTuple):
    """Totals of conserved quantities crossing the system boundary.

    Each array has shape (..., n_tags, layout.size). Only the conserved
    entries (volume and additive masses) are meaningful.
    """

    inflow: jnp.ndarray  # added by boundary_in
    outflow: jnp.ndarray  # removed by boundary_out
    transformed: jnp.ndarray  # net change from transform (+ created, - destroyed)


def empty_ledger(layout: VQIPLayout, n_in: int, n_out: int, n_transform: int, shape=()):
    s = tuple(shape)
    z = lambda n: jnp.zeros(s + (n, layout.size))  # noqa: E731
    return Ledger(z(n_in), z(n_out), z(n_transform))


def _record(table, tag, amount, layout):
    c = layout.conserved
    return table.at[..., tag, c].add(amount[..., c])


def _limited_volume(request, available, tau):
    """Volume actually moved: request limited to [0, available]."""
    available = jnp.maximum(available, 0.0)
    return smooth.clip(request, 0.0, available, tau)


def transfer(layout: VQIPLayout, S, src: int, dst: int, request, tau=0.0):
    """Move up to `request` volume from store src to store dst.

    The moved VQIP has src's concentrations (`v_change_vqip`), is removed with
    `extract_vqip` and added with `sum_vqip`, so it behaves like a WSIMOD
    pull followed by a push. At most src's volume is moved.

    Returns:
        (S, moved): updated stores and the VQIP that was moved.
    """
    if src == dst:
        raise ValueError(f"transfer from store {src} to itself")
    source = S[..., src, :]
    amount = _limited_volume(request, source[..., 0], tau)
    moved = vq.v_change(layout, source, amount)
    S = S.at[..., src, :].set(vq.extract(layout, source, moved))
    S = S.at[..., dst, :].set(vq.sum_(layout, S[..., dst, :], moved))
    return S, moved


def boundary_in(layout: VQIPLayout, S, ledger: Ledger, dst: int, vqip, tag: int):
    """Add water entering the system (e.g. precipitation) to store dst."""
    S = S.at[..., dst, :].set(vq.sum_(layout, S[..., dst, :], vqip))
    ledger = ledger._replace(inflow=_record(ledger.inflow, tag, vqip, layout))
    return S, ledger


def boundary_out(
    layout: VQIPLayout, S, ledger: Ledger, src: int, request, tag: int, tau=0.0
):
    """Remove up to `request` volume from store src out of the system.

    Returns:
        (S, ledger, removed): the removed VQIP has src's concentrations.
    """
    source = S[..., src, :]
    amount = _limited_volume(request, source[..., 0], tau)
    removed = vq.v_change(layout, source, amount)
    S = S.at[..., src, :].set(vq.extract(layout, source, removed))
    ledger = ledger._replace(outflow=_record(ledger.outflow, tag, removed, layout))
    return S, ledger, removed


def evaporate(
    layout: VQIPLayout, S, ledger: Ledger, src: int, request, tag: int, tau=0.0
):
    """Remove up to `request` pure water from store src (`v_distill_vqip`).

    Additive masses and non-additive concentrations stay in the store.

    Returns:
        (S, ledger, evaporated_volume)
    """
    source = S[..., src, :]
    amount = _limited_volume(request, source[..., 0], tau)
    S = S.at[..., src, :].set(vq.v_distill(layout, source, amount))
    removed = vq.empty(layout, amount.shape).at[..., 0].set(amount)
    ledger = ledger._replace(outflow=_record(ledger.outflow, tag, removed, layout))
    return S, ledger, amount


def transform(layout: VQIPLayout, S, ledger: Ledger, store: int, delta_mass, tag: int):
    """Change additive pollutant masses in a store (e.g. decay, uptake).

    Args:
        delta_mass: shape (..., n_additive). Positive creates mass, negative
            destroys it. Destruction is limited to the mass present.

    Returns:
        (S, ledger, applied): the change actually applied.
    """
    current = S[..., store, layout.add]
    applied = jnp.maximum(delta_mass, -jnp.maximum(current, 0.0))
    S = S.at[..., store, layout.add].add(applied)
    full = vq.empty(layout, applied.shape[:-1]).at[..., layout.add].set(applied)
    ledger = ledger._replace(transformed=_record(ledger.transformed, tag, full, layout))
    return S, ledger, applied


def conserved_totals(layout: VQIPLayout, S):
    """Total volume and additive mass over all stores: shape (..., n_conserved)."""
    return S[..., layout.conserved].sum(axis=-2)


def balance_residual(layout: VQIPLayout, S0, S1, ledger: Ledger):
    """Change in storage minus net boundary and transformation fluxes.

    Zero (to rounding) for every conserved quantity if mass is conserved.
    Shape (..., n_conserved).
    """
    c = layout.conserved
    ds = conserved_totals(layout, S1) - conserved_totals(layout, S0)
    net = (
        ledger.inflow[..., c].sum(-2)
        - ledger.outflow[..., c].sum(-2)
        + ledger.transformed[..., c].sum(-2)
    )
    return ds - net
