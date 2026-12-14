"""Phase 5 gate: the whole compiled model against WSIMOD.

- Every timestep from Python's state: read the Python model's state, run one
  compiled timestep, and compare every state leaf and the recorded flows
  with Python's after the same timestep.
- Free runs against the golden outputs (`Model.run`'s flows, tanks and
  surfaces): five years of the small model, one year of the large one.
- Levels: members of one level share nothing, and members that share keep
  WSIMOD's order.
- Write-back: a compiled state written into WSIMOD objects reads back the
  same, and Python carries on from it as the compiled model does.

Run under XLA's exact mode (conftest.py, deviation D8); the remaining
differences come from libm (`exp`, `pow`).
"""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402

from tests.compiled.conftest import _snapshot, reset_constants  # noqa: E402
from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import (
    RUN_KWARGS,
    build_model,
)  # noqa: E402
from tests.compiled.make_golden import golden_path, load_golden  # noqa: E402
from tests.compiled.test_golden import assert_frames_match  # noqa: E402
from wsimod.arcs.arcs import Arc  # noqa: E402
from wsimod.compiled import compile as compile_model  # noqa: E402
from wsimod.compiled.frontend import CompileError  # noqa: E402

RTOL = 1e-11
ATOL = 1e-12


def python_step(model, date, layout):
    """One `Model.run` timestep -> every arc's `vqip_out` before
    `end_timestep` (n_arcs, L)."""
    for node in model.nodelist:
        node.t = date
        node.monthyear = date.to_period("M")
    for item in model.orchestration:
        for node_type, function in item.items():
            for node in model.nodes_type.get(node_type, {}).values():
                getattr(node, function)()
    for name in model.river_discharge_order:
        model.nodes[name].distribute()
    flows = np.array(
        [[a.vqip_out.get(n, 0.0) for n in layout.names] for a in model.arcs.values()]
    )
    for node in model.nodes.values():
        node.end_timestep()
    for arc in model.arcs.values():
        arc.end_timestep()
    return flows


def leaves(tree):
    return {
        jax.tree_util.keystr(path): np.asarray(v)
        for path, v in jax.tree_util.tree_flatten_with_path(tree)[0]
    }


def assert_state_close(got, exp, where, rtol=RTOL, atol=ATOL):
    got, exp = leaves(got), leaves(exp)
    assert got.keys() == exp.keys()
    present = {
        k[: -len("['present']")]: v for k, v in exp.items() if k.endswith("['present']")
    }
    for k, e in exp.items():
        g = got[k]
        if e.dtype.kind in "bi":
            np.testing.assert_array_equal(g, e, err_msg=f"{where} {k}")
            continue
        if k.endswith("['queue']"):  # only the keys WSIMOD has
            keep = present[k[: -len("['queue']")]][..., None]
            g, e = np.where(keep, g, 0.0), np.where(keep, e, 0.0)
        ok = np.abs(g - e) <= rtol * np.maximum(np.abs(e), np.abs(g)) + atol
        assert ok.all(), f"{where} {k}: got {g[~ok][:4]}, expected {e[~ok][:4]}"


def check_levels(cm):
    """No two members of a level share state; sharing members keep order."""
    for step in cm.steps:
        fps = [cm._footprint(int(n), step.sites, k) for k, n in enumerate(step.members)]
        level = np.full(len(step.members), -1)
        for i, row in enumerate(step.levels):
            for p in row[row >= 0]:
                level[p] = i
        assert (level >= 0).all(), step.kind
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                if fps[i] & fps[j]:
                    assert level[i] < level[j], (step.kind, i, j)


# ----------------------------------------------------------------------------
# Small model
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small():
    model = build_model()
    cm = compile_model(model)
    return model, cm, jax.jit(cm.step)


def test_levels_small(small):
    check_levels(small[1])


def test_unsupported_models_are_rejected():
    model = build_model()
    sewer, land = model.nodes["sewer"], model.nodes["land"]
    model.add_instantiated_arcs(
        list(model.arcs.values()) + [Arc(name="flood", in_port=sewer, out_port=land)]
    )
    with pytest.raises(CompileError, match="Sewer -> Land"):
        compile_model(model)


def test_every_step_from_python_state_small(small):
    model, cm, step = small
    model = build_model()  # a fresh copy: this test runs it in Python
    for t in range(365):
        before = cm.read_state(model)
        flows_py = python_step(model, cm.dates[t], cm.layout)
        state, rec = step(cm.params, before, t)
        assert_state_close(state, cm.read_state(model), f"t={t}")
        assert_state_close({"flows": rec["flows"]}, {"flows": flows_py}, f"t={t} flows")


def test_free_run_matches_golden_small(small):
    _, cm, _ = small
    out = cm.simulate()
    frames = out.to_wsimod(
        record_tanks=RUN_KWARGS["record_tanks"],
        record_surfaces=RUN_KWARGS["record_surfaces"],
    )
    assert_frames_match(frames, load_golden())


def test_write_back_small(small):
    _, cm, step = small
    state = cm.state
    for t in range(30):
        state, _ = step(cm.params, state, t)
    model = build_model()
    from wsimod.compiled.model import write_back

    write_back(cm, model, state)
    # Reads back exactly.
    assert_state_close(cm.read_state(model), state, "read back", rtol=0, atol=0)
    # Python carries on as the compiled model does.
    for t in range(30, 40):
        state, _ = step(cm.params, state, t)
        python_step(model, cm.dates[t], cm.layout)
    assert_state_close(cm.read_state(model), state, "carried on")


# ----------------------------------------------------------------------------
# Large model (local only)
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def large():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
    cm = compile_model(model, dates=model.dates[: large_model.N_STEPS])
    # Model.load set WSIMOD's global constants (FLOAT_ACCURACY = 1e-9), and
    # conftest resets them before each test: keep them to run Python again.
    return model, cm, _snapshot()


@pytest.mark.large
def test_levels_large(large):
    check_levels(large[1])


@pytest.mark.large
def test_every_step_from_python_state_large(large):
    model, cm, constants = large
    reset_constants(constants)
    step = jax.jit(cm.step)
    for t in range(5):
        before = cm.read_state(model)
        flows_py = python_step(model, cm.dates[t], cm.layout)
        state, rec = step(cm.params, before, t)
        assert_state_close(state, cm.read_state(model), f"t={t}")
        assert_state_close({"flows": rec["flows"]}, {"flows": flows_py}, f"t={t} flows")


@pytest.mark.large
def test_free_run_matches_golden_large(large):
    if not golden_path("flows", large=True).exists():
        pytest.skip("no local golden outputs: run make_golden --large")
    _, cm, _ = large
    out = cm.simulate(cm.params, cm.state)
    flows, tanks, _ = out.to_wsimod(
        record_tanks=large_model.RUN_KWARGS.get("record_tanks")
    )
    golden_flows, golden_tanks = load_golden(large=True)
    assert_frames_match([flows], [golden_flows])
    if len(golden_tanks):
        assert_frames_match([tanks], [golden_tanks])
