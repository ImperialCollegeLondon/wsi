"""The frontend reads structure, forcing, state and parameters faithfully, and
rejects models whose behaviour the compiled backend wouldn't reproduce."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax")

from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import (
    RUN_KWARGS,
    build_model,
)  # noqa: E402
from wsimod.compiled import capture, frontend  # noqa: E402
from wsimod.compiled.layout import VQIPLayout  # noqa: E402
from wsimod.core import constants  # noqa: E402
from wsimod.nodes.land import Land  # noqa: E402
from wsimod.nodes.tanks import Tank  # noqa: E402


def run_frames(model, dates):
    flows, tanks, _, surfaces = model.run(dates=dates, **RUN_KWARGS)
    return [pd.DataFrame(x) for x in (flows, tanks, surfaces)]


# ----------------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------------


def test_structure_small():
    model = build_model()
    s = frontend.analyse(model).structure

    assert s.nodes == tuple(model.nodes)
    assert s.arcs == tuple(model.arcs)
    assert s.float_accuracy == constants.FLOAT_ACCURACY
    assert s.layout == VQIPLayout.from_constants()
    for name, arc in model.arcs.items():
        i = s.arc_index[name]
        assert s.nodes[s.arc_in[i]] == arc.in_port.name
        assert s.nodes[s.arc_out[i]] == arc.out_port.name
    for name, node in model.nodes.items():
        i = s.node_index[name]
        assert [s.arcs[a] for a in s.node_in_arcs[i]] == list(node.in_arcs)
        assert [s.arcs[a] for a in s.node_out_arcs[i]] == list(node.out_arcs)

    # One step per orchestration entry with nodes, in order.
    expected = [
        (key, fn, [n.name for n in model.nodes_type[key].values()])
        for entry in model.orchestration
        for key, fn in entry.items()
        if model.nodes_type.get(key)
    ]
    got = [
        (st.type_key, st.function, [s.nodes[i] for i in st.nodes]) for st in s.schedule
    ]
    assert got == expected
    assert [s.nodes[i] for i in s.river_order] == ["river"]

    assert [(n, sf) for n, sf, _ in s.surfaces] == [
        ("land", "rural"),
        ("land", "urban"),
        ("land", "arable"),
        ("land", "garden"),
    ]
    assert s.handlers["river"]["pull_set_handler"]["default"] == (
        "River.pull_set_river"
    )
    assert s.handlers["land"]["push_set_handler"][("Demand", "Garden")] == (
        "GardenSurface.receive_irrigation_demand"
    )
    # Every object is in exactly one group, at its index.
    for path, (cls, i) in s.object_index.items():
        assert s.groups[cls][i] == path


def test_forcing_small():
    model = build_model()
    dates = model.dates[10:400]
    f = frontend.analyse(model, dates=dates).forcing

    assert list(f.dates) == list(dates)
    assert not f.missing
    land = model.nodes["land"]
    for var in ("precipitation", "et0", "temperature"):
        expected = [land.data_input_dict[(var, d)] for d in dates]
        np.testing.assert_array_equal(f.daily[(("nodes", "land"), var)], expected)
    # Surface data is monthly, with an index from each date to its month.
    arable = land.get_surface("arable")
    path = ("nodes", "land", "surfaces", 2)
    monthly = f.monthly[(path, "nhx-fertiliser")]
    for t, d in enumerate(dates):
        month = pd.Timestamp(d).to_period("M")
        assert f.months[f.month_index[t]] == month
        assert (
            monthly[f.month_index[t]]
            == arable.data_input_dict[("nhx-fertiliser", month)]
        )


def test_forcing_missing_values_are_nan_and_counted():
    model = build_model()
    dates = model.dates[:30]
    del model.nodes["land"].data_input_dict[("et0", dates[5])]
    f = frontend.analyse(model, dates=dates).forcing
    # Land, river and demand share one data dict, so all three see it.
    assert f.missing == {(("nodes", n), "et0"): 1 for n in ("land", "river", "demand")}
    assert np.isnan(f.daily[(("nodes", "land"), "et0")][5])
    assert np.isnan(f.daily[(("nodes", "river"), "et0")][5])


# ----------------------------------------------------------------------------
# Write-back
# ----------------------------------------------------------------------------


def test_write_back_without_running_changes_nothing():
    """Phase 2 gate: analyse, write back unchanged values, nothing changes."""
    model = build_model()
    layout = VQIPLayout.from_constants()  # after build_model sets pollutants
    model.run(dates=model.dates[:100], verbose=False)
    fe = frontend.analyse(model)
    frontend.write_back(model, fe, state=fe.state[0], params=fe.params[0])

    for category, (values, meta) in (("state", fe.state), ("params", fe.params)):
        values2, meta2 = capture.capture(model, layout, category)
        assert meta2 == meta
        for path in values:
            np.testing.assert_array_equal(values2[path], values[path], str(path))

    # And the model continues exactly as an untouched copy does.
    reference = build_model()
    reference.run(dates=reference.dates[:100], verbose=False)
    later = model.dates[100:200]
    for a, b in zip(run_frames(model, later), run_frames(reference, later)):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


# ----------------------------------------------------------------------------
# Rejections
# ----------------------------------------------------------------------------


def rejects(model, match):
    with pytest.raises(frontend.CompileError, match=match):
        frontend.analyse(model)


def test_rejects_instance_monkeypatch():
    model = build_model()
    model.nodes["sewer"].make_discharge = lambda: None
    rejects(model, r"sewer\.make_discharge: function .*lambda")


def test_rejects_bound_foreign_method():
    def my_discharge(self):
        return None

    model = build_model()
    sewer = model.nodes["sewer"]
    sewer.make_discharge = my_discharge.__get__(sewer)
    rejects(model, r"sewer\.make_discharge: method .*my_discharge")


def test_rejects_patched_handler():
    model = build_model()
    model.nodes["river"].pull_check_handler["default"] = lambda vqip=None: vqip
    rejects(model, r"river\.pull_check_handler\['default'\]")


def test_rejects_class_patch(monkeypatch):
    monkeypatch.setattr(Tank, "pull_storage", lambda self, vqip: vqip)
    rejects(build_model(), r"class Tank\.pull_storage replaced")


def test_rejects_extension_patch():
    model = build_model()
    sewer = model.nodes["sewer"]
    sewer._patched_make_discharge = sewer.make_discharge
    rejects(model, r"patched by a WSIMOD extension")


def test_rejects_unsupported_orchestration_step():
    model = build_model()
    model.orchestration = model.orchestration + [{"River": "distribute"}]
    rejects(model, r"River\.distribute on node river")


def test_rejects_changed_surface_functions():
    model = build_model()
    surface = model.nodes["land"].get_surface("arable")
    surface.processes = surface.processes[:-1]  # drop adsorption
    rejects(model, r"land/arable: function lists")


def test_rejects_decay():
    model = build_model()
    surface = model.nodes["land"].get_surface("rural")
    surface.decays = {"phosphate": {"constant": 0.01, "exponent": 1.005}}
    rejects(model, r"decay is not supported")


def test_rejects_layout_without_model_pollutants():
    model = build_model()
    layout = VQIPLayout.from_pollutants(["phosphate", "temperature"])
    with pytest.raises(frontend.CompileError, match="VQIP layout must contain"):
        frontend.analyse(model, layout=layout)


def test_reports_every_problem_at_once():
    model = build_model()
    model.nodes["sewer"].make_discharge = lambda: None
    model.orchestration = model.orchestration + [{"Land": "unknown_step"}]
    with pytest.raises(frontend.CompileError) as err:
        frontend.analyse(model)
    assert len(err.value.problems) == 2


def test_land_with_irrigation_surface_rejected():
    model = build_model()
    land: Land = model.nodes["land"]
    land.irrigation_functions = land.irrigation_functions + [
        land.irrigation_functions[0]
    ]
    rejects(model, "IrrigationSurfaces are not supported")


# ----------------------------------------------------------------------------
# Large model
# ----------------------------------------------------------------------------


@pytest.mark.large
def test_large_model_analyses():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
    dates = model.dates[: large_model.N_STEPS]
    fe = frontend.analyse(model, dates=dates)
    s = fe.structure
    assert len(s.nodes) == len(model.nodes)
    assert not fe.forcing.missing
    # Deterministic river order: same rivers, by decreasing upstreamness,
    # ties by name.
    order = [s.nodes[i] for i in s.river_order]
    assert sorted(order) == sorted(model.river_discharge_order)
    level = frontend.river_upstreamness(model)
    assert order == sorted(order, key=lambda n: (-level[n], n))
    # The "Foul" orchestration entry runs make_discharge on Sewers.
    assert any(st.type_key == "Foul" for st in s.schedule)
