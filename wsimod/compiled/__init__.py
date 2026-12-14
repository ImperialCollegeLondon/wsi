"""Compiled (JAX) backend for WSIMOD.

Build and explore a model in normal WSIMOD, then compile it to a fixed-
structure JAX model for Monte Carlo and gradient-based calibration. See
docs/design/compile.md.

Requires the optional dependency `jax` (`pip install wsimod[compiled]`).
Importing this package switches JAX to 64-bit floats, which the compiled
model needs to reproduce WSIMOD's results.
"""

try:
    import jax
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "wsimod.compiled needs JAX: pip install 'wsimod[compiled]'"
    ) from e

jax.config.update("jax_enable_x64", True)

from .layout import VQIPLayout  # noqa: E402
from .model import CompiledModel, Results  # noqa: E402


def compile(model, dates=None) -> CompiledModel:
    """Compile a WSIMOD model (structure, parameters, state and forcing for
    `dates`, default all) into a `CompiledModel`. Raises `CompileError`
    listing everything that is not supported."""
    return CompiledModel(model, dates=dates)


__all__ = ["VQIPLayout", "CompiledModel", "Results", "compile"]
