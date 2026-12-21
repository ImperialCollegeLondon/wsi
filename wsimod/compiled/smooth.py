"""Exact or smoothed limits.

With `tau == 0` these are the exact `min`, `max` and `clip`. With `tau > 0`
they are smooth relaxations of width `tau` (in the units of the arguments),
for gradient-based calibration:

    smooth min(a, b) = (a + b - sqrt((a - b)^2 + tau^2)) / 2  <= min(a, b)
    smooth max(a, b) = (a + b + sqrt((a - b)^2 + tau^2)) / 2  >= max(a, b)

`clip` additionally applies the exact bounds after smoothing, so a smoothed
clip is still guaranteed to stay within [lo, hi]. That is what lets the
primitives keep conservation and non-negativity exact when smoothing is on.

`tau` must be a static Python float: choosing exact or smooth changes the
traced program.
"""

import jax.numpy as jnp


def minimum(a, b, tau=0.0):
    if tau == 0:
        return jnp.minimum(a, b)
    return (a + b - jnp.sqrt((a - b) ** 2 + tau**2)) / 2


def maximum(a, b, tau=0.0):
    if tau == 0:
        return jnp.maximum(a, b)
    return (a + b + jnp.sqrt((a - b) ** 2 + tau**2)) / 2


def clip(x, lo, hi, tau=0.0):
    """x limited to [lo, hi] (assumes lo <= hi)."""
    if tau == 0:
        return jnp.minimum(jnp.maximum(x, lo), hi)
    soft = minimum(maximum(x, lo, tau), hi, tau)
    return jnp.clip(soft, lo, hi)
