import copy
import inspect
import os
import platform

import pytest

# XLA rounds differently from Python in two ways (deviation D8): XLA:CPU
# contracts a*b + c into fused multiply-adds, and the algebraic simplifier
# rewrites expressions such as (a / b) / c into a / (b * c). The equivalence
# tests compare with Python exactly, so they run with both off. This must be
# set before JAX starts its backend. (The ISA limit is x86 only: elsewhere the
# tests' tolerances absorb the FMA difference.)
EXACT_XLA_FLAGS = ["--xla_disable_hlo_passes=algsimp"]
if platform.machine().lower() in ("x86_64", "amd64"):
    EXACT_XLA_FLAGS.append("--xla_cpu_max_isa=AVX")
os.environ["XLA_FLAGS"] = " ".join(
    [os.environ.get("XLA_FLAGS", "")] + EXACT_XLA_FLAGS
).strip()

from wsimod.core import constants  # noqa: E402 (after XLA_FLAGS)


def _snapshot():
    return {
        k: copy.deepcopy(v)
        for k, v in vars(constants).items()
        if not k.startswith("__") and not inspect.ismodule(v) and not callable(v)
    }


def reset_constants(snapshot=None):
    """Put wsimod.core.constants back to WSIMOD's import-time values."""
    for k, v in (snapshot or PRISTINE).items():
        setattr(constants, k, copy.deepcopy(v))


# Taken when pytest imports this conftest, before any test module (some of
# which build models at collection time).
PRISTINE = _snapshot()


@pytest.fixture(autouse=True)
def isolate_wsimod_constants():
    """Run every test with WSIMOD's default constants, and restore them after.

    WSIMOD keeps model settings in module globals: building the test model
    sets the pollutants, and Model.load sets the pollutants and
    FLOAT_ACCURACY from the config (the large model uses 1e-9). Without this,
    one test's model changes the results of models built later in the
    session (docs/design/wsimod-bugs.md #17).
    """
    reset_constants()
    yield
    reset_constants()


def pytest_addoption(parser):
    parser.addoption(
        "--run-large",
        action="store_true",
        default=False,
        help="run tests on the local-only large reference model (slow)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "large: uses the local-only large reference model (slow)"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-large"):
        return
    skip = pytest.mark.skip(reason="large-model test: use --run-large")
    for item in items:
        if "large" in item.keywords:
            item.add_marker(skip)
