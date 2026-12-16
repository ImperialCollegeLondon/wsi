"""Phase 4 gate: distribution against WSIMOD.

Every top-level push_distributed / pull_distributed call of a Python run is
replayed through the kernels, from a blank network state holding only the
call's footprint (the flows of the arcs on its routes and the state of the
receivers they end at), and the reply and the footprint afterwards must match
Python's. With the exact XLA settings in conftest.py (deviation D8) the
match is bit for bit; the tolerance only allows for libm (`exp` in River's
pull check) and for platforms where FMA can't be turned off.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import build_model  # noqa: E402
from tests.compiled.net_trace import CallTrace, recording, trace_calls  # noqa: E402
from wsimod.arcs.arcs import Arc  # noqa: E402
from wsimod.compiled import frontend  # noqa: E402
from wsimod.compiled import network as nw  # noqa: E402
from wsimod.compiled.frontend import CompileError  # noqa: E402
from wsimod.core import constants  # noqa: E402
from wsimod.nodes.distribution import UnlimitedDistribution  # noqa: E402
from wsimod.nodes.nodes import Node  # noqa: E402
from wsimod.nodes.sewer import Sewer  # noqa: E402
from wsimod.nodes.storage import Groundwater, Reservoir, River  # noqa: E402
from wsimod.nodes.waste import Waste  # noqa: E402
from wsimod.nodes.wtw import FWTW, WWTW  # noqa: E402
from wsimod.orchestration.model import Model  # noqa: E402

RTOL = 1e-13


class Replayer:
    """Replays recorded calls, one jitted function per (direction, tag, K)."""

    def __init__(self, net, params, state):
        self.net = net
        self.params = params
        blank = jax.tree_util.tree_map(lambda x: np.zeros_like(np.asarray(x)), state)
        for g in blank.values():
            if "present" in g:
                g["present"][:, :2] = True
        self.blank = blank
        self.fns = {}
        self.sites = {}

    def site(self, c):
        """The call's CallSite, K padded to a power of two, at least 16 (fewer
        compilations; padding must not change any result)."""
        key = (c.caller, c.direction, repr(c.of_type), repr(c.tag))
        if key not in self.sites:
            cs = self.net.call_site([c.caller], c.direction, c.of_type, c.tag)
            K = cs.arcs.shape[1]
            pad = ((0, 0), (0, max(16, 1 << (K - 1).bit_length()) - K))
            self.sites[key] = nw.CallSite(
                cs.direction,
                cs.tag,
                np.pad(cs.arcs, pad, constant_values=len(self.net.arcs)),
                np.pad(cs.valid, pad, constant_values=False),
                cs.fast,
                cs.fast_send,
            )
        return self.sites[key]

    def fn(self, c, cs):
        key = (c.direction, repr(c.tag), cs.arcs.shape[1])
        if key not in self.fns:
            net = self.net
            routes = nw.Routes(net, c.direction, c.tag)
            run = nw.push_distributed if c.direction == "push" else nw.pull_distributed

            def f(params, state, arcs, valid, fast, fast_send, amount):
                site = nw.CallSite(c.direction, c.tag, arcs, valid, fast, fast_send)
                return run(net, params, state, site, amount, routes=routes)

            self.fns[key] = jax.jit(f)
        return self.fns[key]

    def replay(self, c):
        st = jax.tree_util.tree_map(np.copy, self.blank)
        arcs = list(c.arcs)
        for k in ("flow_in", "vqip_in"):
            st["arcs"][k][arcs] = c.before["arcs"][k]
        for g, rows in c.rows.items():
            for k, v in c.before[g].items():
                st[g][k][list(rows)] = v
        cs = self.site(c)
        new, reply = self.fn(c, cs)(
            self.params,
            jax.tree_util.tree_map(jnp.asarray, st),
            cs.arcs,
            cs.valid,
            cs.fast,
            cs.fast_send,
            jnp.asarray(c.amount)[None],
        )
        got = {"arcs": {k: np.asarray(new["arcs"][k])[arcs] for k in st["arcs"]}}
        for g, rows in c.rows.items():
            got[g] = {k: np.asarray(v)[list(rows)] for k, v in new[g].items()}
        return np.asarray(reply)[0], got


def check_call(i, c, reply, got):
    where = f"call {i} (t={c.t}, {c.caller} {c.direction} {c.of_type} {c.tag!r})"
    scale = float(np.max(np.abs(c.amount), initial=0.0))
    pairs = [("reply", reply, c.reply, None)]
    for g, values in c.after.items():
        for k, exp in values.items():
            before = c.before[g][k]
            if k == "present":
                np.testing.assert_array_equal(got[g][k], exp, err_msg=where)
                continue
            if k == "queue":
                keep = values["present"][..., None]
                exp = np.where(keep, exp, 0.0)
                pairs.append((f"{g}.{k}", np.where(keep, got[g][k], 0.0), exp, None))
                continue
            pairs.append((f"{g}.{k}", got[g][k], exp, before))
    for name, g, e, ref in pairs:
        g, e = np.asarray(g, dtype=float), np.asarray(e, dtype=float)
        mag = np.abs(e) if ref is None else np.maximum(np.abs(e), np.abs(ref))
        ok = np.abs(g - e) <= RTOL * np.maximum(mag, scale)
        assert ok.all(), f"{where} {name}: got {g[~ok][:4]}, expected {e[~ok][:4]}"


def replay_all(net, params, state, trace):
    rp = Replayer(net, params, state)
    for i, c in enumerate(trace.calls):
        reply, got = rp.replay(c)
        check_call(i, c, reply, got)


@pytest.fixture(scope="module")
def small():
    # The Python run happens here, under the model's own pollutant settings
    # (each test starts with WSIMOD's defaults, see conftest.py).
    model = build_model()
    fe = frontend.analyse(model)
    net, params, state = nw.build(fe, model)
    trace = trace_calls(model, net, fe.forcing.dates[:365])
    return net, params, state, trace


def test_routes_small(small):
    net = small[0]
    routes = {net.arcs[a]: r for a, r in enumerate(net.routes("push"))}
    # River -> mixer junction -> outlet (Waste).
    r = routes["river_to_mixer"]
    assert [net.arcs[a] for a in r.arcs] == ["river_to_mixer", "mixer_to_outlet"]
    assert (net.nodes[r.terminal], r.check, r.set) == ("outlet", "accept", "waste")
    # The distribution junction only forwards to Node/River/Waste/Reservoir,
    # so FWTW's push to it is refused there.
    r = routes["fwtw_to_dist"]
    assert (net.nodes[r.terminal], r.check, r.set) == ("distribution", "zero", "deny")
    garden = net.routes("push", ("Demand", "Garden"))[net.arcs.index("demand_to_land")]
    assert (garden.check, garden.set) == ("garden", "garden")
    pull = net.routes("pull")[net.arcs.index("dist_to_demand")]
    assert [net.arcs[a] for a in pull.arcs] == ["dist_to_demand", "fwtw_to_dist"]
    assert pull.check == pull.set == "fwtw"


def test_unsupported_calls_are_rejected(small):
    net = small[0]
    # Pulling through the mixer junction (three in arcs) isn't supported.
    with pytest.raises(CompileError, match="junction mixer has 3 pull arcs"):
        net.call_site(["outlet"], "pull")


def test_replay_small_one_year(small):
    net, params, state, trace = small
    kinds = {(c.caller, c.direction) for c in trace.calls}
    assert {("sewer", "push"), ("demand", "pull"), ("reservoir", "pull")} <= kinds
    replay_all(net, params, state, trace)


@pytest.mark.large
def test_replay_large():
    if not large_model.available():
        pytest.skip("large model not present")
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
    dates = model.dates[: large_model.N_STEPS]
    fe = frontend.analyse(model, dates=dates)
    net, params, state = nw.build(fe, model)
    trace = trace_calls(model, net, dates[:5])
    replay_all(net, params, state, trace)


# ----------------------------------------------------------------------------
# Random states on a network with every receiver kind
# ----------------------------------------------------------------------------
# The models rarely bind an arc capacity, exhaust MAXITER or mix preferences;
# here every call does some of that. `src` pushes to one arc of each push
# kind (directly and through junctions, two routes ending at one receiver),
# `lsrc` pushes to sewers with each sewer tag, and `dst` pulls from one arc
# of each pull kind. Each case randomises arc capacities, preferences and
# flows, receiver states and parameters, the amount and `of_type`, then makes
# one call in WSIMOD and replays it.

N_RANDOM = 400
TYPES = [
    "Waste",
    "Groundwater",
    "Reservoir",
    "Sewer",
    "WWTW",
    "River",
    "Node",
    "FWTW",
    "UnlimitedDistribution",
]


def every_kind_model():
    n = {}

    def add(cls, name, **kw):
        n[name] = cls(name=name, **kw)

    for name in ("src", "lsrc", "dst", "j1", "j2", "j3", "j4", "j5", "j6", "j7"):
        add(Node, name)
    for name in ("waste", "waste2"):
        add(Waste, name)
    for name in ("gw", "gw2", "gw3"):
        add(Groundwater, name, capacity=100, area=10)
    for name in ("res", "res2", "res3"):
        add(Reservoir, name, capacity=100, area=10)
    add(River, "river")
    add(River, "river_up")
    add(Sewer, "sewer", capacity=50, pipe_timearea={0: 0.3, 1: 0.5, 2: 0.2})
    add(Sewer, "sewer2", capacity=50, pipe_time=1)
    add(WWTW, "wwtw")
    add(FWTW, "fwtw")
    add(UnlimitedDistribution, "udist")
    links = [
        ("src", t)
        for t in ("waste", "gw", "res", "sewer", "wwtw", "river", "fwtw")
        + ("j1", "j2", "j3", "j5")
    ]
    # j1 -> Waste; j2 -> Groundwater (refused: junctions forward to
    # Node/River/Waste/Reservoir only); j3 -> j4 -> river; j5 -> waste.
    links += [("j1", "waste2"), ("j2", "gw2"), ("j3", "j4"), ("j4", "river")]
    links += [("j5", "waste"), ("lsrc", "sewer"), ("lsrc", "sewer2")]
    links += [
        (s, "dst")
        for s in ("gw3", "res3", "river_up", "fwtw", "wwtw", "waste2", "udist")
        + ("j6", "j7")
    ]
    links += [("res2", "j6"), ("gw", "j7")]
    model = Model()
    model.add_instantiated_nodes(list(n.values()))
    model.add_instantiated_arcs(
        [Arc(name=f"{i}_{o}", in_port=n[i], out_port=n[o]) for i, o in links]
    )
    return model


def _vqip(rng, volume):
    d = {"volume": volume}
    for p in constants.ADDITIVE_POLLUTANTS:
        d[p] = volume * rng.uniform(0, 5) if rng.random() < 0.8 else 0.0
    for p in constants.NON_ADDITIVE_POLLUTANTS:
        d[p] = rng.uniform(0, 20)
    return d


def _volume(rng, high):
    u = rng.random()
    if u < 0.1:
        return 0.0
    if u < 0.15:  # around FLOAT_ACCURACY
        return rng.uniform(0, 1e-8)
    return rng.uniform(0, high)


def randomise(model, rng):
    unbounded = constants.UNBOUNDED_CAPACITY
    for a in model.arcs.values():
        u = rng.random()
        a.capacity = unbounded if u < 0.4 else 0.0 if u < 0.45 else rng.uniform(0, 30)
        a.preference = float(rng.choice([1.0, rng.uniform(0.1, 10), 1e10, 1e-10]))
        a.flow_in = _volume(rng, 10) if rng.random() < 0.5 else 0.0
        a.vqip_in = _vqip(rng, a.flow_in)
    nodes = model.nodes
    for name in ("gw", "gw2", "gw3", "res", "res2", "res3"):
        tank = nodes[name].tank
        tank.capacity = rng.uniform(0, 100)
        tank.storage = _vqip(rng, _volume(rng, max(tank.capacity, 1)))
    for name in ("river", "river_up"):
        nodes[name].tank.storage = _vqip(rng, _volume(rng, 100))
    nodes["river_up"].mrf = _volume(rng, 20)
    for name in ("sewer", "sewer2"):
        node = nodes[name]
        tank = node.sewer_tank
        tank.capacity = rng.uniform(0, 60)
        tank.internal_arc.capacity = (
            unbounded if rng.random() < 0.5 else rng.uniform(0, 30)
        )
        # WSIMOD keeps queue keys 0 and 1; others come and go.
        queue = {
            k: _vqip(rng, _volume(rng, 10))
            for k in range(4)
            if k < 2 or rng.random() < 0.4
        }
        tank.internal_arc.queue = queue
        tank.internal_arc.flow_in = _volume(rng, 5)
        tank.active_storage = _vqip(rng, _volume(rng, 10))
        tank.storage = node.sum_vqip(tank.active_storage, node.empty_vqip())
        for v in queue.values():
            tank.storage = node.sum_vqip(tank.storage, v)
    wwtw = nodes["wwtw"]
    wwtw.treatment_throughput_capacity = rng.uniform(0, 40)
    wwtw.stormwater_tank.capacity = rng.uniform(0, 30)
    wwtw.stormwater_tank.storage = _vqip(
        rng, _volume(rng, wwtw.stormwater_tank.capacity)
    )
    wwtw.current_input = _vqip(rng, _volume(rng, 40))
    wwtw.treated = _vqip(rng, _volume(rng, 30))
    fwtw = nodes["fwtw"]
    tank = fwtw.service_reservoir_tank
    tank.capacity = rng.uniform(0, 30)
    tank.storage = _vqip(rng, _volume(rng, tank.capacity))
    fwtw.total_pulled = _vqip(rng, _volume(rng, 10))


def random_call(model, rng):
    """Make one random top-level call in WSIMOD."""
    of_type = None if rng.random() < 0.5 else [t for t in TYPES if rng.random() < 0.6]
    u = rng.random()
    if u < 0.15:
        tag = str(rng.choice(["default", "Sewer", "Land", "Demand"]))
        model.nodes["lsrc"].push_distributed(_vqip(rng, _volume(rng, 150)), tag=tag)
    elif u < 0.55:
        vqip = _vqip(rng, _volume(rng, 150))
        model.nodes["src"].push_distributed(vqip, of_type=of_type)
    else:
        volume = {"volume": _volume(rng, 150)}
        model.nodes["dst"].pull_distributed(volume, of_type=of_type)


def test_random_network(capsys):
    model = every_kind_model()
    fe = frontend.analyse(model, dates=pd.date_range("2000-01-01", periods=1))
    net, params, state = nw.build(fe, model)
    kinds = {(r.check, r.set) for d in ("push", "pull") for r in net.routes(d)}
    kinds |= {(r.check, r.set) for r in net.routes("push", "Land")}
    assert {
        ("accept", "waste"),
        ("storage", "storage"),
        ("sewer", "sewer"),
        ("sewer", "sewer_land"),
        ("wwtw", "wwtw"),
        ("accept", "river"),
        ("zero", "deny"),
        ("river", "river"),
        ("fwtw", "fwtw"),
        ("reuse", "reuse"),
        ("unlimited", "unlimited"),
    } <= kinds
    rp = Replayer(net, params, state)
    unmet = 0
    for seed in range(N_RANDOM):
        rng = np.random.default_rng(seed)
        randomise(model, rng)
        rp.params = nw.build(fe, model)[1]
        trace = CallTrace()
        with recording(model, net, trace):
            random_call(model, rng)
        (c,) = trace.calls
        reply, got = rp.replay(c)
        check_call(seed, c, reply, got)
        unmet += (
            c.reply[0] > 1e-6 if c.direction == "push" else c.reply[0] < c.amount - 1e-6
        )
    capsys.readouterr()  # WSIMOD's "Maxiter reached" / "deny" prints
    assert unmet > N_RANDOM // 5  # capacities do bind
