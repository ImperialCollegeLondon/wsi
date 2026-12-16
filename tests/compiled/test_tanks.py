"""Array tanks reproduce wsimod.nodes.tanks exactly (apart from D7).

Each test applies a random sequence of operations to a WSIMOD tank and to
its array state, and compares every reply and the state after each step.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
hypothesis = pytest.importorskip("hypothesis")

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from tests.compiled.test_vqip import (  # noqa: E402
    assert_same,
    layouts,
    vqip_dicts,
    wsimod_constants,
)
from wsimod.compiled import tanks  # noqa: E402
from wsimod.core import constants  # noqa: E402
from wsimod.nodes.tanks import QueueTank, ResidenceTank  # noqa: E402

SETTINGS = settings(max_examples=150, deadline=None)
N_SLOTS = 5  # travel times 0..3 plus the end-of-step shift
capacities = st.one_of(
    st.just(0.0),
    st.floats(1e-6, 1e9, allow_nan=False, allow_subnormal=False),
    st.just(constants.UNBOUNDED_CAPACITY),
)
# Like the VQIP strategies, non-zero amounts stay well above the subnormal
# range, so ratios with volumes can't underflow (deviation D7).
amounts = st.one_of(
    st.just(0.0), st.floats(1e-12, 2e9, allow_nan=False, allow_subnormal=False)
)


def assert_state(layout, arrays, tank, names):
    for array_name, attr in names:
        assert_same(layout, arrays[array_name], getattr(tank, attr))


# ----------------------------------------------------------------------------
# Tank and ResidenceTank
# ----------------------------------------------------------------------------

TANK_OPS = (
    "push",
    "push_force",
    "pull",
    "get_avail",
    "get_excess",
    "pull_ponded",
    "evaporate",
    "pull_pollutants",
    "pull_outflow",
)


@st.composite
def tank_cases(draw):
    layout = draw(layouts())
    capacity = draw(capacities)
    residence_time = draw(st.floats(0.5, 50))
    initial = draw(vqip_dicts(layout))
    ops = []
    for _ in range(draw(st.integers(1, 8))):
        op = draw(st.sampled_from(TANK_OPS))
        arg = draw(vqip_dicts(layout)) if op in ("push", "push_force") else None
        if op == "pull_pollutants":
            arg = draw(vqip_dicts(layout))
        ops.append((op, arg, draw(amounts)))
    return layout, capacity, residence_time, initial, ops


@given(tank_cases())
@SETTINGS
def test_tank_sequences(case):
    layout, capacity, residence_time, initial, ops = case
    with wsimod_constants(layout):
        tank = ResidenceTank(
            residence_time=residence_time,
            capacity=capacity,
            initial_storage=dict(initial),
        )
        S = layout.to_array(initial)
        for op, arg, amount in ops:
            if op == "push":
                expected = tank.push_storage(dict(arg))
                S, got = tanks.push_storage(layout, S, capacity, layout.to_array(arg))
            elif op == "push_force":
                expected = tank.push_storage(dict(arg), force=True)
                S, got = tanks.push_storage(
                    layout, S, capacity, layout.to_array(arg), force=True
                )
            elif op == "pull":
                expected = tank.pull_storage({"volume": amount})
                S, got = tanks.pull_storage(layout, S, amount)
            elif op == "get_avail":
                expected = tank.get_avail({"volume": amount})
                got = tanks.get_avail(layout, S, amount)
            elif op == "get_excess":
                expected = tank.get_excess({"volume": amount})
                got = tanks.get_excess(layout, S, capacity, amount)
            elif op == "pull_ponded":
                expected = tank.pull_ponded()
                S, got = tanks.pull_ponded(layout, S, capacity)
            elif op == "evaporate":
                expected = {"volume": tank.evaporate(amount)}
                S, got = tanks.evaporate(layout, S, amount)
                got = np.asarray(got)
                assert got == expected["volume"], (got, expected)
                expected = got = None
            elif op == "pull_pollutants":
                expected = tank.pull_pollutants(dict(arg))
                S, got = tanks.pull_pollutants(layout, S, layout.to_array(arg))
            elif op == "pull_outflow":
                expected = tank.pull_outflow()
                S, got = tanks.pull_outflow(layout, S, residence_time)
            if expected is not None:
                assert_same(layout, got, expected)
            assert_same(layout, S, tank.storage)


# ----------------------------------------------------------------------------
# QueueTank
# ----------------------------------------------------------------------------

QUEUE_OPS = (
    "push",
    "push_force",
    "pull",
    "pull_exact",
    "pull_ponded",
    "update_queue",
    "end_timestep",
)


@st.composite
def queue_cases(draw):
    layout = draw(layouts())
    capacity = draw(capacities)
    initial = draw(vqip_dicts(layout))
    ops = []
    for _ in range(draw(st.integers(1, 12))):
        op = draw(st.sampled_from(QUEUE_OPS))
        vqip = draw(vqip_dicts(layout))
        if op == "push" and draw(st.booleans()):
            # below FLOAT_ACCURACY (and not near-subnormal, deviation D7)
            vqip["volume"] = draw(st.one_of(st.just(0.0), st.floats(1e-15, 2e-11)))
        ops.append((op, vqip, draw(amounts), draw(st.integers(0, 3))))
    return layout, capacity, initial, ops


def queue_arrays(layout, tank):
    """A WSIMOD QueueTank's queue as (slots, L) values and a presence mask."""
    queue = np.zeros((N_SLOTS, layout.size))
    present = np.zeros(N_SLOTS, dtype=bool)
    for k, v in tank.internal_arc.queue.items():
        queue[k] = layout.to_array(v)
        present[k] = True
    return queue, present


def assert_queue_state(layout, state, tank):
    assert_same(layout, state["storage"], tank.storage)
    assert_same(layout, state["active"], tank.active_storage)
    queue, present = queue_arrays(layout, tank)
    np.testing.assert_array_equal(np.asarray(state["present"]), present)
    for k in np.flatnonzero(present):
        assert_same(layout, state["queue"][k], layout.to_dict(queue[k]))
    assert float(state["flow_in"]) == tank.internal_arc.flow_in


@given(queue_cases())
@SETTINGS
def test_queue_tank_sequences(case):
    layout, capacity, initial, ops = case
    fa = constants.FLOAT_ACCURACY
    with wsimod_constants(layout):
        tank = QueueTank(capacity=capacity, initial_storage=dict(initial))
        state = tanks.queue_init(layout, layout.to_array(initial), N_SLOTS)
        for op, vqip, amount, time in ops:
            got = expected = None
            if op == "push":
                expected = tank.push_storage(dict(vqip), time=time)
                state, got = tanks.queue_push_storage(
                    layout,
                    state,
                    capacity,
                    layout.to_array(vqip),
                    time,
                    fa,
                    constants.UNBOUNDED_CAPACITY,
                )
            elif op == "push_force":
                expected = tank.push_storage(dict(vqip), force=True)
                state, got = tanks.queue_push_storage(
                    layout,
                    state,
                    capacity,
                    layout.to_array(vqip),
                    time,
                    fa,
                    constants.UNBOUNDED_CAPACITY,
                    force=True,
                )
            elif op == "pull":
                expected = tank.pull_storage({"volume": amount})
                state, got = tanks.queue_pull_storage(layout, state, amount)
            elif op == "pull_exact":
                expected = tank.pull_storage_exact(dict(vqip))
                state, got = tanks.queue_pull_storage_exact(
                    layout, state, layout.to_array(vqip)
                )
            elif op == "pull_ponded":
                expected = tank.pull_ponded()
                state, got = tanks.queue_pull_ponded(layout, state, capacity)
            elif op == "update_queue":
                tank.internal_arc.update_queue(direction="push")
                state = tanks.queue_update(layout, state)
            elif op == "end_timestep":
                tank.end_timestep()
                state = tanks.queue_end_timestep(layout, state)
            if expected is not None:
                assert_same(layout, got, expected)
            assert_queue_state(layout, state, tank)
