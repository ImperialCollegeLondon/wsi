"""Distribution: how nodes push and pull water along arcs.

Reproduces WSIMOD's message passing (`Node.push_distributed`,
`pull_distributed`, `get_connected`, `Arc.send_*`, and the handlers of the
nodes that receive water) as array kernels over a batch of callers.

Routes. A message into a junction `Node` is forwarded along its single out
(push) or in (pull) arc, so at compile time every (arc, tag) gets a route:
the arc, then the arcs through pass-through junctions, ending at a terminal
receiver whose handler is one of a fixed set of kinds (`PUSH_CHECK`, ...).
WSIMOD's recursion along a route is replayed exactly: all checks (which see
the state before the message changes anything), then a forward pass of the
amounts each arc passes on, the terminal's handler, and a backward pass of
replies and arc flows. Route lengths are padded, so the program size does not
depend on them.

Batches. Every kernel takes a batch of callers (B), each with up to K arcs
(padded with -1). Each state array has a spare last row; masked members read
and write there. Callers in one batch must not share any arc or receiver
(phase 5 schedules them so), which makes batched results identical to
WSIMOD's one-at-a-time order.

See docs/design/compile-phase4.md.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from wsimod.core import constants as C

from . import tanks as tk
from . import vqip as vq
from .frontend import CompileError, Frontend
from .layout import VQIPLayout
from .tanks import changed_volume as cv

# ----------------------------------------------------------------------------
# Handler kinds, by the qualified name of the function WSIMOD registered
# ----------------------------------------------------------------------------

JUNCTION = "junction"

PUSH_CHECK = {
    "Node.push_check_deny": "zero",
    "Node.push_check_accept": "accept",
    "Tank.get_excess": "storage",
    "Sewer.push_check_sewer": "sewer",
    "WWTW.push_check_sewer": "wwtw",
    "GardenSurface.calculate_irrigation_demand": "garden",
    "Node.__init__.<locals>.<lambda>": JUNCTION,
}
PUSH_SET = {
    "Node.push_set_deny": "deny",
    "Waste.push_set_accept": "waste",
    "Storage.push_set_storage": "storage",
    "Sewer.push_set_sewer": "sewer",
    "Sewer.push_set_land": "sewer_land",
    "WWTW.push_set_sewer": "wwtw",
    "River.push_set_river": "river",
    "GardenSurface.receive_irrigation_demand": "garden",
    "Node.__init__.<locals>.<lambda>": JUNCTION,
}
PULL_CHECK = {
    "Node.pull_check_deny": "zero",
    "Tank.get_avail": "storage",
    "FWTW.pull_check_fwtw": "fwtw",
    "WWTW.pull_check_reuse": "reuse",
    "River.pull_check_river": "river",
    "UnlimitedDistribution.__init__.<locals>.<lambda>": "unlimited",
    "Node.pull_check_basic": JUNCTION,
}
PULL_SET = {
    "Node.pull_set_deny": "deny",
    "Storage.__init__.<locals>.<lambda>": "storage",
    "FWTW.pull_set_fwtw": "fwtw",
    "WWTW.pull_set_reuse": "reuse",
    "River.pull_set_river": "river",
    "UnlimitedDistribution.pull_set_unlimited": "unlimited",
    "Node.pull_distributed": JUNCTION,
}

# Junction Node's forwarding filter (Node.__init__ handlers).
JUNCTION_OF_TYPE = ["Node", "River", "Waste", "Reservoir"]

# Receiver state and parameters, by receiver group. Each entry is
# name -> attribute path from the node (state may include trackers, which
# reset every timestep but matter within one).
RECEIVERS = {
    "storage": {
        "classes": ("Groundwater", "Reservoir"),
        "state": {"storage": ("tank", "storage")},
        "params": {"capacity": ("tank", "capacity")},
    },
    "river": {
        "classes": ("River",),
        "state": {"storage": ("tank", "storage")},
        "params": {
            "mrf": ("mrf",),
            "length": ("length",),
            "velocity": ("velocity",),
            "damp": ("damp",),
        },
    },
    "sewer": {
        "classes": ("Sewer",),
        "state": {
            "storage": ("sewer_tank", "storage"),
            "active": ("sewer_tank", "active_storage"),
            "queue": ("sewer_tank", "internal_arc", "queue"),
            "flow_in": ("sewer_tank", "internal_arc", "flow_in"),
        },
        "params": {
            "capacity": ("sewer_tank", "capacity"),
            "arc_capacity": ("sewer_tank", "internal_arc", "capacity"),
        },
    },
    "wwtw": {
        "classes": ("WWTW",),
        "state": {
            "current_input": ("current_input",),
            "stormwater": ("stormwater_tank", "storage"),
            "treated": ("treated",),
        },
        "params": {
            "throughput": ("treatment_throughput_capacity",),
            "stormwater_capacity": ("stormwater_tank", "capacity"),
        },
    },
    "fwtw": {
        "classes": ("FWTW",),
        "state": {
            "service": ("service_reservoir_tank", "storage"),
            "total_pulled": ("total_pulled",),
        },
        "params": {},
    },
    "unlimited": {
        "classes": ("UnlimitedDistribution",),
        "state": {"supplied": ("supplied",)},
        "params": {},
    },
    "garden": {
        "classes": (),  # Land nodes with a garden handler, see NetIndex
        "state": {
            "storage": ("storage",),
            "evaporation": ("evaporation",),
            "precipitation": ("precipitation",),
        },
        "params": {"capacity": ("capacity",), "area": ("area",)},
    },
}

# Which receiver group each handler kind reads and writes.
KIND_GROUP = {
    "storage": "storage",
    "river": "river",
    "sewer": "sewer",
    "sewer_land": "sewer",
    "wwtw": "wwtw",
    "reuse": "wwtw",
    "fwtw": "fwtw",
    "unlimited": "unlimited",
    "garden": "garden",
}

DIRECTIONS = ("push", "pull")


def _get(obj, path):
    for attr in path:
        obj = getattr(obj, attr)
    return obj


def _type_name(node):
    """The class name WSIMOD's of_type filters see (ResidentialDemand -> Demand)."""
    return type(node).__name__


# ----------------------------------------------------------------------------
# Static index
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Route:
    """One (arc, direction, tag)'s path to its terminal receiver."""

    arcs: Tuple[int, ...]
    terminal: int  # node index (the last arc's receiver), or -1
    check: str  # terminal kind of check
    set: str  # terminal kind of set
    problem: Optional[str] = None  # why WSIMOD's behaviour isn't supported


@dataclass
class NetIndex:
    """Static description of the network (numpy arrays; closed over by jit)."""

    layout: VQIPLayout
    float_accuracy: float
    maxiter: int
    nodes: Tuple[str, ...]
    node_type: Tuple[str, ...]  # WSIMOD class names (as of_type sees them)
    arcs: Tuple[str, ...]
    arc_in: np.ndarray
    arc_out: np.ndarray
    node_in_arcs: Tuple[Tuple[int, ...], ...]
    node_out_arcs: Tuple[Tuple[int, ...], ...]
    handlers: Mapping[str, Mapping[str, Mapping[Any, str]]]
    # receiver group -> node indices (in group order); node -> local index
    groups: Dict[str, Tuple[int, ...]]
    local: Dict[str, np.ndarray]  # group -> (n_nodes,) local index or -1
    # sewer push_set_land travel times: (n_sewer + 1, T) ints, -1 padded
    timearea_times: np.ndarray = None
    sewer_pipe_time: np.ndarray = None
    queue_slots: int = 2
    garden_surface: Dict[int, int] = field(
        default_factory=dict
    )  # node -> surface position
    _routes: Dict[Tuple[str, Any], Tuple[Route, ...]] = field(default_factory=dict)
    _tables: Dict[Tuple[str, Any], Dict[str, np.ndarray]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    def routes(self, direction, tag="default"):
        key = (direction, tag)
        if key not in self._routes:
            self._routes[key] = tuple(
                self._route(a, direction, tag) for a in range(len(self.arcs))
            )
        return self._routes[key]

    def _handler(self, node, direction, what, tag):
        table = self.handlers[self.nodes[node]][f"{direction}_{what}_handler"]
        if tag not in table:
            return None
        kinds = {
            ("push", "check"): PUSH_CHECK,
            ("push", "set"): PUSH_SET,
            ("pull", "check"): PULL_CHECK,
            ("pull", "set"): PULL_SET,
        }[(direction, what)]
        return kinds.get(table[tag], f"unknown:{table[tag]}")

    def _route(self, arc, direction, tag):
        arcs = [arc]
        seen = set()
        while True:
            node = int(
                self.arc_out[arcs[-1]] if direction == "push" else self.arc_in[arcs[-1]]
            )
            name = self.nodes[node]
            check = self._handler(node, direction, "check", tag)
            setk = self._handler(node, direction, "set", tag)
            if check is None or setk is None:
                return Route(
                    tuple(arcs), node, "?", "?", f"{name} has no handler for {tag!r}"
                )
            if check.startswith("unknown") or setk.startswith("unknown"):
                return Route(
                    tuple(arcs), node, "?", "?", f"{name}: unsupported handler"
                )
            if (check == JUNCTION) != (setk == JUNCTION):
                return Route(
                    tuple(arcs), node, "?", "?", f"{name}: mixed junction handlers"
                )
            if check != JUNCTION:
                if (
                    direction == "pull"
                    and check == "river"
                    and any(
                        self.node_type[int(self.arc_in[u])] in ("River", "Node")
                        for u in self.node_in_arcs[node]
                    )
                ):
                    return Route(
                        tuple(arcs),
                        node,
                        "?",
                        "?",
                        f"{name}: pulls from River/Node upstream",
                    )
                if (check, setk) == ("garden", "garden") and node not in (
                    self.garden_surface
                ):
                    return Route(tuple(arcs), node, "?", "?", f"{name}: no garden")
                return Route(tuple(arcs), node, check, setk)
            # A junction forwards with tag "default" along its single arc.
            onward = (
                self.node_out_arcs[node]
                if direction == "push"
                else self.node_in_arcs[node]
            )
            if len(onward) == 0:
                return Route(tuple(arcs), node, "zero", "deny_empty")
            if len(onward) > 1:
                return Route(
                    tuple(arcs),
                    node,
                    "?",
                    "?",
                    f"junction {name} has {len(onward)} {direction} arcs",
                )
            nxt = onward[0]
            if direction == "push":
                if self.node_type[int(self.arc_out[nxt])] not in JUNCTION_OF_TYPE:
                    # Node.push_distributed's fast path refuses the arc.
                    return Route(tuple(arcs), node, "zero", "deny")
            if nxt in seen:
                return Route(tuple(arcs), node, "?", "?", "junction cycle")
            seen.add(nxt)
            arcs.append(nxt)
            tag = "default"

    def table(self, direction, tag="default"):
        """Padded route arrays for (direction, tag)."""
        key = (direction, tag)
        if key not in self._tables:
            routes = self.routes(direction, tag)
            D = max([len(r.arcs) for r in routes] + [1])
            A = len(self.arcs)
            arcs = np.full((A + 1, D), A, dtype=int)  # padded with the spare arc
            length = np.zeros(A + 1, dtype=int)
            terminal = np.full(A + 1, -1, dtype=int)
            check = np.array([r.check for r in routes] + ["zero"], dtype=object)
            setk = np.array([r.set for r in routes] + ["deny"], dtype=object)
            for a, r in enumerate(routes):
                arcs[a, : len(r.arcs)] = r.arcs
                length[a] = len(r.arcs)
                terminal[a] = r.terminal
            self._tables[key] = {
                "arcs": arcs,
                "length": length,
                "terminal": terminal,
                "check": check,
                "set": setk,
            }
        return self._tables[key]

    # ------------------------------------------------------------------
    # Call sites
    # ------------------------------------------------------------------

    def call_site(self, callers, direction, of_type=None, tag="default"):
        """Static arrays for `callers` (node names) calling
        `{direction}_distributed(..., of_type, tag)`."""
        rows, fast, fast_send = [], [], []
        problems = []
        routes = self.routes(direction, tag)
        for name in callers:
            node = self.nodes.index(name)
            all_arcs = (
                self.node_out_arcs[node]
                if direction == "push"
                else self.node_in_arcs[node]
            )
            other = self.arc_out if direction == "push" else self.arc_in
            if of_type is None:
                arcs = list(all_arcs)
            else:
                types = [of_type] if isinstance(of_type, str) else list(of_type)
                arcs = [
                    a
                    for t in types
                    for a in all_arcs
                    if self.node_type[int(other[a])] == t
                ]
            is_fast = len(all_arcs) == 1
            # Python: `any(x in of_type for x, y in arcs_type.items() if y)`
            send = is_fast and (
                of_type is None or self.node_type[int(other[all_arcs[0]])] in of_type
            )
            used = list(all_arcs) if is_fast and send else arcs
            for a in used if not (is_fast and not send) else []:
                if routes[a].problem:
                    problems.append(
                        f"{name} {direction} {of_type} {tag!r}: {routes[a].problem}"
                    )
            rows.append(list(all_arcs[:1]) if is_fast else arcs)
            fast.append(is_fast)
            fast_send.append(send)
        if problems:
            raise CompileError(problems)
        K = max([len(r) for r in rows] + [1])
        A = len(self.arcs)
        arr = np.full((len(rows), K), A, dtype=int)
        valid = np.zeros((len(rows), K), dtype=bool)
        for i, r in enumerate(rows):
            arr[i, : len(r)] = r
            valid[i, : len(r)] = True
        return CallSite(
            direction=direction,
            tag=tag,
            arcs=arr,
            valid=valid,
            fast=np.array(fast, dtype=bool),
            fast_send=np.array(fast_send, dtype=bool),
        )


@dataclass(frozen=True, eq=False)
class CallSite:
    direction: str
    tag: Any
    arcs: np.ndarray  # (B, K) arc indices, padded with the spare arc
    valid: np.ndarray  # (B, K)
    fast: np.ndarray  # (B,) one arc in that direction: WSIMOD's fast path
    fast_send: np.ndarray  # (B,) fast path and of_type allows the arc


# ----------------------------------------------------------------------------
# Building from a frontend
# ----------------------------------------------------------------------------


def build(fe: Frontend, model):
    """(NetIndex, params, state) for a model analysed by `frontend.analyse`.

    State holds the receivers' current values and the arcs' flows (zero at
    the start of a timestep). Params hold every value the kernels use as a
    runtime input.
    """
    s = fe.structure
    layout = s.layout
    nodes = s.nodes
    node_type = tuple(_type_name(model.nodes[n]) for n in nodes)
    groups = {g: [] for g in RECEIVERS}
    for i, n in enumerate(nodes):
        for g, spec in RECEIVERS.items():
            if node_type[i] in spec["classes"]:
                groups[g].append(i)
    # Land nodes whose ("Demand", "Garden") handlers belong to a garden.
    garden_surface = {}
    for i, n in enumerate(nodes):
        node = model.nodes[n]
        handler = getattr(node, "push_check_handler", {}).get(("Demand", "Garden"))
        owner = getattr(handler, "__self__", None)
        surfaces = getattr(node, "surfaces", [])
        if owner is not None and owner in surfaces:
            # Its position, so any copy of the model can be read.
            garden_surface[i] = surfaces.index(owner)
            groups["garden"].append(i)
    local = {}
    for g, members in groups.items():
        arr = np.full(len(nodes), -1, dtype=int)
        arr[list(members)] = np.arange(len(members))
        local[g] = arr

    def obj_for(g, i):
        node = model.nodes[nodes[i]]
        return node.surfaces[garden_surface[i]] if g == "garden" else node

    # Sewer queue: travel times used by push_set_sewer / push_set_land.
    sewers = groups["sewer"]
    times = [[int(t) for t in model.nodes[nodes[i]].pipe_timearea] for i in sewers]
    width = max([len(t) for t in times] + [1])
    timearea_times = np.full((len(sewers) + 1, width), -1, dtype=int)
    for j, t in enumerate(times):
        timearea_times[j, : len(t)] = t
    pipe_time = np.array(
        [int(model.nodes[nodes[i]].pipe_time) for i in sewers] + [0], dtype=int
    )
    extra = [int(model.nodes[nodes[i]].sewer_tank.number_of_timesteps) for i in sewers]
    present_keys = [
        k for i in sewers for k in model.nodes[nodes[i]].sewer_tank.internal_arc.queue
    ]
    longest = max(
        [int(x) for x in np.ravel(timearea_times)]
        + list(pipe_time)
        + present_keys
        + [1]
    ) + max(extra + [0])
    queue_slots = int(longest) + 2

    index = NetIndex(
        layout=layout,
        float_accuracy=s.float_accuracy,
        maxiter=int(C.MAXITER),
        nodes=nodes,
        node_type=node_type,
        arcs=s.arcs,
        arc_in=s.arc_in,
        arc_out=s.arc_out,
        node_in_arcs=s.node_in_arcs,
        node_out_arcs=s.node_out_arcs,
        handlers=s.handlers,
        groups={g: tuple(m) for g, m in groups.items()},
        local=local,
        timearea_times=timearea_times,
        sewer_pipe_time=pipe_time,
        queue_slots=queue_slots,
        garden_surface=garden_surface,
    )
    params = {
        "arc_capacity": np.array(
            [model.arcs[a].capacity for a in s.arcs] + [0.0], dtype=float
        ),
        "arc_preference": np.array(
            [model.arcs[a].preference for a in s.arcs] + [0.0], dtype=float
        ),
    }
    for g, spec in RECEIVERS.items():
        members = groups[g]
        params[g] = {
            name: np.array([float(_get(obj_for(g, i), path)) for i in members] + [0.0])
            for name, path in spec["params"].items()
        }
    params["sewer"]["timearea"] = np.zeros_like(timearea_times, dtype=float)
    for j, i in enumerate(sewers):
        for k, frac in enumerate(model.nodes[nodes[i]].pipe_timearea.values()):
            params["sewer"]["timearea"][j, k] = float(frac)
    state = read_state(index, model)
    to_jnp = partial(jax.tree_util.tree_map, jnp.asarray)
    return index, to_jnp(params), to_jnp(state)


def _vqip_rows(names, dicts):
    out = np.array([[d.get(n, 0.0) for n in names] for d in dicts], dtype=float)
    return out.reshape(len(dicts), len(names))


def receiver_object(index: NetIndex, model, group, node):
    """The WSIMOD object holding a receiver's state (a garden: its surface)."""
    obj = model.nodes[index.nodes[node]]
    if group == "garden":
        return obj.surfaces[index.garden_surface[node]]
    return obj


def read_rows(index: NetIndex, model, group, rows):
    """State of receivers `rows` (local indices) of `group`, from WSIMOD."""
    names = index.layout.names
    objs = [receiver_object(index, model, group, index.groups[group][r]) for r in rows]
    out = {}
    for name, path in RECEIVERS[group]["state"].items():
        values = [_get(o, path) for o in objs]
        if name == "queue":
            Q = index.queue_slots
            q = np.zeros((len(objs), Q, len(names)))
            present = np.zeros((len(objs), Q), dtype=bool)
            for j, d in enumerate(values):
                for k, v in d.items():
                    q[j, k] = [v.get(n, 0.0) for n in names]
                    present[j, k] = True
            out["queue"], out["present"] = q, present
        elif name == "flow_in":
            out[name] = np.array([float(v) for v in values], dtype=float)
        else:
            out[name] = _vqip_rows(names, values)
    return out


def read_arcs(index: NetIndex, model, arcs):
    """`flow_in` and `vqip_in` of arcs (indices), from WSIMOD."""
    objs = [model.arcs[index.arcs[a]] for a in arcs]
    return {
        "flow_in": np.array([a.flow_in for a in objs], dtype=float),
        "vqip_in": _vqip_rows(index.layout.names, [a.vqip_in for a in objs]),
    }


def _with_spare(rows):
    """Append the spare row (zeros; a queue's spare row has keys 0 and 1)."""
    out = {}
    for k, v in rows.items():
        spare = np.zeros((1,) + v.shape[1:], dtype=v.dtype)
        if k == "present":
            spare[0, :2] = True
        out[k] = np.concatenate([v, spare])
    return out


def read_state(index: NetIndex, model):
    """Receiver state and arc flows of the whole network, from WSIMOD (NumPy)."""
    state = {
        g: _with_spare(read_rows(index, model, g, range(len(index.groups[g]))))
        for g in RECEIVERS
    }
    state["arcs"] = _with_spare(read_arcs(index, model, range(len(index.arcs))))
    return state


# ----------------------------------------------------------------------------
# Receivers: one kernel per handler kind
# ----------------------------------------------------------------------------
# Each takes (net, params, state, node, ...) where node is (B,) global node
# indices and mask (B,) selects the members whose terminal is of this kind.
# Checks return volumes; sets return (state, reply VQIP).


def _rows(net, group, node, mask):
    """Local row of each node in `group`; the spare row where masked out."""
    local = jnp.asarray(net.local[group])
    n = len(net.groups[group])
    idx = local[jnp.clip(node, 0, len(net.nodes) - 1)]
    return jnp.where(mask & (idx >= 0), idx, n)


def _scatter(state, group, name, rows, values):
    return {
        **state,
        group: {**state[group], name: state[group][name].at[rows].set(values)},
    }


def _riverrc(p, rows):
    total_time = p["length"][rows] / p["velocity"][rows]
    kt = p["damp"][rows] * total_time
    nonzero = kt != 0
    kt_safe = jnp.where(nonzero, kt, 1.0)
    return jnp.where(nonzero, 1 - kt_safe + kt_safe * jnp.exp(-1 / kt_safe), 1.0)


def push_check(net, params, state, kind, node, request, mask):
    """Volume a receiver's push check returns (request None: no vqip)."""
    L = net.layout
    if kind in ("zero",):
        return jnp.zeros(node.shape)
    if kind == "accept":
        if request is None:
            return jnp.full(node.shape, C.UNBOUNDED_CAPACITY)
        return request
    if kind == "storage":
        r = _rows(net, "storage", node, mask)
        S = state["storage"]["storage"][r]
        req = None if request is None else request
        return tk.get_excess(L, S, params["storage"]["capacity"][r], req)[..., 0]
    if kind == "sewer":
        r = _rows(net, "sewer", node, mask)
        S = state["sewer"]["storage"][r]
        cap = params["sewer"]["capacity"][r]
        excess = cv(S[..., 0], jnp.maximum(cap - S[..., 0], 0.0))
        if request is None:
            return excess
        return cv(excess, jnp.minimum(excess, request))
    if kind == "wwtw":
        r = _rows(net, "wwtw", node, mask)
        w = state["wwtw"]
        p = params["wwtw"]
        throughput = jnp.maximum(p["throughput"][r] - w["current_input"][r, 0], 0.0)
        Sst = w["stormwater"][r]
        tank = cv(
            Sst[..., 0], jnp.maximum(p["stormwater_capacity"][r] - Sst[..., 0], 0.0)
        )
        vol = tank + throughput
        if request is None:
            return vol
        return cv(request, jnp.minimum(vol, request))
    if kind == "garden":
        from .land import garden_demand_from

        r = _rows(net, "garden", node, mask)
        g = state["garden"]
        p = params["garden"]
        return garden_demand_from(
            net.float_accuracy,
            g["storage"][r],
            g["evaporation"][r],
            g["precipitation"][r],
            p["capacity"][r],
            p["area"][r],
        )
    raise ValueError(f"no push check kernel for {kind}")


def push_set(net, params, state, kind, node, x, mask):
    """A receiver's push set -> (state, reply)."""
    L = net.layout
    zeros = jnp.zeros_like(x)
    if kind in ("deny", "deny_empty"):
        return state, x
    if kind == "waste":
        return state, zeros
    if kind == "storage":
        r = _rows(net, "storage", node, mask)
        S, reply = tk.push_storage(
            L, state["storage"]["storage"][r], params["storage"]["capacity"][r], x
        )
        return _scatter(state, "storage", "storage", r, S), reply
    if kind == "river":
        r = _rows(net, "river", node, mask)
        S, _ = tk.push_storage(L, state["river"]["storage"][r], 0.0, x, force=True)
        return _scatter(state, "river", "storage", r, S), zeros
    if kind in ("sewer", "sewer_land"):
        r = _rows(net, "sewer", node, mask)
        qt = {k: v[r] for k, v in state["sewer"].items()}
        cap = params["sewer"]["capacity"][r]
        arc_cap = params["sewer"]["arc_capacity"][r]
        fa = net.float_accuracy
        if kind == "sewer":
            time = jnp.asarray(net.sewer_pipe_time)[r]
            qt, reply = tk.queue_push_storage(L, qt, cap, x, time, fa, arc_cap)
        else:
            times = jnp.asarray(net.timearea_times)[r]
            fracs = params["sewer"]["timearea"][r]
            reply = zeros
            for k in range(times.shape[-1]):
                use = times[:, k] >= 0
                part = vq.v_change(L, x, x[..., 0] * fracs[:, k])
                qt2, reply_k = tk.queue_push_storage(
                    L, qt, cap, part, jnp.maximum(times[:, k], 0), fa, arc_cap
                )
                qt = jax.tree_util.tree_map(lambda a, b: tk._where(use, a, b), qt2, qt)
                reply = tk._where(use, vq.sum_(L, reply, reply_k), reply)
        sewer = {k: state["sewer"][k].at[r].set(qt[k]) for k in qt}
        return {**state, "sewer": sewer}, reply
    if kind == "wwtw":
        r = _rows(net, "wwtw", node, mask)
        w = {k: v[r] for k, v in state["wwtw"].items()}
        p = params["wwtw"]
        throughput = jnp.maximum(p["throughput"][r] - w["current_input"][..., 0], 0.0)
        sent = vq.v_change(L, x, jnp.minimum(throughput, x[..., 0]))
        current = vq.sum_(L, w["current_input"], sent)
        all_sent = sent[..., 0] == x[..., 0]
        rest = vq.v_change(L, x, x[..., 0] - sent[..., 0])
        storm, rest_reply = tk.push_storage(
            L, w["stormwater"], p["stormwater_capacity"][r], rest
        )
        storm = tk._where(all_sent, w["stormwater"], storm)
        small = rest_reply[..., 0] < net.float_accuracy
        reply = tk._where(all_sent | small, zeros, rest_reply)
        state = _scatter(state, "wwtw", "current_input", r, current)
        return _scatter(state, "wwtw", "stormwater", r, storm), reply
    if kind == "garden":
        r = _rows(net, "garden", node, mask)
        S = vq.sum_(L, state["garden"]["storage"][r], x)
        return _scatter(state, "garden", "storage", r, S), zeros
    raise ValueError(f"no push set kernel for {kind}")


def pull_check(net, params, state, kind, node, request, mask):
    """Volume a source's pull check returns (request None: no vqip)."""
    L = net.layout
    if kind == "zero":
        return jnp.zeros(node.shape)
    if kind == "unlimited":
        return jnp.full(node.shape, C.UNBOUNDED_CAPACITY)
    if kind in ("storage", "fwtw"):
        group, name = (
            ("storage", "storage") if kind == "storage" else ("fwtw", "service")
        )
        r = _rows(net, group, node, mask)
        return tk.get_avail(L, state[group][name][r], request)[..., 0]
    if kind == "reuse":
        r = _rows(net, "wwtw", node, mask)
        return state["wwtw"]["treated"][r, 0]
    if kind == "river":
        r = _rows(net, "river", node, mask)
        vol = state["river"]["storage"][r, 0] + 0.0  # + upstream (none allowed)
        mrf = params["river"]["mrf"][r] / _riverrc(params["river"], r)
        avail = jnp.maximum(vol - mrf, 0.0)
        if request is None:
            return cv(vol, avail)
        return cv(vol, jnp.minimum(avail, request))
    raise ValueError(f"no pull check kernel for {kind}")


def pull_set(net, params, state, kind, node, request, mask):
    """A source's pull set for `request` (volume) -> (state, reply VQIP)."""
    L = net.layout
    zeros = jnp.zeros(node.shape + (L.size,))
    if kind in ("deny", "deny_empty"):
        return state, zeros
    if kind == "unlimited":
        r = _rows(net, "unlimited", node, mask)
        reply = zeros.at[..., 0].set(request)
        # A pure running total (nothing reads it), shared by every caller:
        # callers in one batch add to it (deviation D9). The reply carries
        # no pollutants, so adding equals WSIMOD's sum_vqip.
        supplied = state["unlimited"]["supplied"].at[r].add(reply)
        return {**state, "unlimited": {"supplied": supplied}}, reply
    if kind in ("storage", "fwtw"):
        group, name = (
            ("storage", "storage") if kind == "storage" else ("fwtw", "service")
        )
        r = _rows(net, group, node, mask)
        S, reply = tk.pull_storage(L, state[group][name][r], request)
        state = _scatter(state, group, name, r, S)
        if kind == "fwtw":
            total = vq.sum_(L, state["fwtw"]["total_pulled"][r], reply)
            state = _scatter(state, "fwtw", "total_pulled", r, total)
        return state, reply
    if kind == "reuse":
        r = _rows(net, "wwtw", node, mask)
        treated = state["wwtw"]["treated"][r]
        vol = jnp.minimum(request, treated[..., 0])
        reply = vq.v_change(L, treated, vol)
        treated = vq.v_change(L, treated, treated[..., 0] - vol)
        return _scatter(state, "wwtw", "treated", r, treated), reply
    if kind == "river":
        r = _rows(net, "river", node, mask)
        avail = pull_check(net, params, state, "river", node, request, mask)
        S, pulled = tk.pull_storage(L, state["river"]["storage"][r], avail)
        # pull_distributed upstream of River/Node finds nothing (checked).
        reply = vq.sum_(L, pulled, zeros)
        return _scatter(state, "river", "storage", r, S), reply
    raise ValueError(f"no pull set kernel for {kind}")


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------


def _level_rows(x, level):
    """x[b, level[b]] for (B, D, ...) arrays."""
    idx = level.reshape(level.shape + (1,) * (x.ndim - 1))
    return jnp.take_along_axis(x, idx, axis=1)[:, 0]


class Routes:
    """Route kernels for one (direction, tag).

    `arcs_used` (any array of arc indices) limits the terminal kinds traced
    and the number of levels scanned to what those arcs need.
    """

    def __init__(self, net: NetIndex, direction, tag, arcs_used=None):
        self.net = net
        self.direction = direction
        self.tag = tag
        t = net.table(direction, tag)
        self.t = t
        spare = len(net.arcs)
        used = (
            np.arange(spare + 1)
            if arcs_used is None
            else np.unique(np.append(np.ravel(arcs_used), spare))
        )
        self.D = int(max(t["length"][used].max(), 1))
        self.check_names = sorted(set(t["check"].tolist()))
        self.set_names = sorted(set(t["set"].tolist()))
        self.check_kinds = sorted(set(t["check"][used].tolist()) - {"?"})
        self.set_kinds = sorted(set(t["set"][used].tolist()) - {"?"})
        self.check_code = jnp.asarray(
            [self.check_names.index(k) for k in t["check"].tolist()]
        )
        self.set_code = jnp.asarray(
            [self.set_names.index(k) for k in t["set"].tolist()]
        )
        self.arcs = jnp.asarray(t["arcs"][:, : self.D])
        self.length = jnp.asarray(t["length"])
        self.terminal = jnp.asarray(t["terminal"])

    def _gather(self, params, state, a):
        ra = self.arcs[a]  # (B, D)
        return (
            ra,
            self.length[a],
            self.terminal[a],
            params["arc_capacity"][ra],
            state["arcs"]["flow_in"][ra],
        )

    def _terminal_check(self, params, state, a, term, request, active):
        fn = push_check if self.direction == "push" else pull_check
        code = self.check_code[a]
        out = jnp.zeros(term.shape)
        for kind in self.check_kinds:
            mask = active & (code == self.check_names.index(kind))
            vol = fn(self.net, params, state, kind, term, request, mask)
            out = jnp.where(mask, vol, out)
        return out

    def _terminal_set(self, params, state, a, term, arg, active):
        fn = push_set if self.direction == "push" else pull_set
        code = self.set_code[a]
        out = jnp.zeros(term.shape + (self.net.layout.size,))
        for kind in self.set_kinds:
            mask = active & (code == self.set_names.index(kind))
            state, reply = fn(self.net, params, state, kind, term, arg, mask)
            out = tk._where(mask, reply, out)
        return state, out

    def _none_checks(self, params, state, a, active):
        """Per level, what each arc's `send_*_check()` returns (B, D)."""
        ra, length, term, cap, flow = self._gather(params, state, a)
        Nt = self._terminal_check(params, state, a, term, None, active)

        def level(E_next, xs):
            i, cap_i, flow_i = xs
            N = jnp.where(length - 1 == i, Nt, 0.0 + E_next)
            E = cv(N, jnp.minimum(cap_i - flow_i, N))
            E_next = jnp.where(i < length, E, E_next)
            return E_next, E_next

        _, E = jax.lax.scan(
            level,
            jnp.zeros(a.shape),
            (jnp.arange(self.D), cap.T, flow.T),
            reverse=True,
        )
        return E.T

    def check(self, params, state, a, active):
        """`arc.send_{push,pull}_check()` volumes for arcs `a` (B,)."""
        return self._none_checks(params, state, a, active)[:, 0]

    def _junction_levels(self, Enone, cap, flow, length, start, step):
        """Forward pass through the junction levels (all but the last).

        `step(carry, N, E)` -> (carry, outputs) applies one level.
        """
        nxt = jnp.concatenate([Enone[:, 1:], jnp.zeros_like(Enone[:, :1])], 1)

        def level(carry, xs):
            i, cap_i, flow_i, nxt_i = xs
            junction = i < length - 1
            new, out = step(carry, nxt_i, cap_i - flow_i)
            carry = jax.tree_util.tree_map(
                lambda a, b: tk._where(junction, a, b), new, carry
            )
            return carry, out

        return jax.lax.scan(
            level, start, (jnp.arange(self.D), cap.T, flow.T, (0.0 + nxt).T)
        )

    def push(self, params, state, a, x, active):
        """`arc.send_push_request(x)` for arcs `a` -> (state, reply)."""
        L = self.net.layout
        spare = len(self.net.arcs)
        ra, length, term, cap, flow = self._gather(params, state, a)
        Enone = self._none_checks(params, state, a, active)

        def apply(v, N, room):
            E = cv(N, jnp.minimum(room, N))
            np_ = vq.v_change(L, v, jnp.maximum(v[..., 0] - E, 0.0))
            w = vq.extract(L, v, np_)
            return w, (np_, w)

        def step(v, nxt, room):
            return apply(v, cv(nxt, jnp.minimum(nxt, v[..., 0])), room)

        v, (nps, ws) = self._junction_levels(Enone, cap, flow, length, x, step)
        nps, ws = jnp.swapaxes(nps, 0, 1), jnp.swapaxes(ws, 0, 1)  # (B, D, L)
        last = jnp.maximum(length - 1, 0)
        room = _level_rows(cap, last) - _level_rows(flow, last)
        N = self._terminal_check(params, state, a, term, v[..., 0], active)
        w, (np_last, _) = apply(v, N, room)
        at_last = (jnp.arange(self.D) == last[:, None])[..., None]
        nps = jnp.where(at_last, np_last[:, None], nps)
        ws = jnp.where(at_last, w[:, None], ws)
        state, reply = self._terminal_set(params, state, a, term, w, active)

        def back(carry, xs):
            reply, flows, vins = carry
            i, ra_i, np_i, w_i = xs
            on = active & (i < length)
            xi = vq.extract(L, w_i, reply)
            rows = jnp.where(on, ra_i, spare)
            flows = flows.at[rows].set(flows[ra_i] + xi[..., 0])
            vins = vins.at[rows].set(vq.sum_(L, vins[ra_i], xi))
            reply = tk._where(on, vq.sum_(L, reply, np_i), reply)
            return (reply, flows, vins), None

        arcs = state["arcs"]
        (reply, flows, vins), _ = jax.lax.scan(
            back,
            (reply, arcs["flow_in"], arcs["vqip_in"]),
            (jnp.arange(self.D), ra.T, jnp.swapaxes(nps, 0, 1), jnp.swapaxes(ws, 0, 1)),
            reverse=True,
        )
        return {**state, "arcs": {"flow_in": flows, "vqip_in": vins}}, reply

    def pull(self, params, state, a, request, active):
        """`arc.send_pull_request({'volume': request})` -> (state, reply)."""
        L = self.net.layout
        spare = len(self.net.arcs)
        ra, length, term, cap, flow = self._gather(params, state, a)
        Enone = self._none_checks(params, state, a, active)

        def apply(r, N, room):
            E = cv(N, jnp.minimum(room, N))
            return r - jnp.maximum(r - E, 0.0), None

        def step(r, nxt, room):
            return apply(r, cv(nxt, jnp.minimum(nxt, r)), room)

        r, _ = self._junction_levels(Enone, cap, flow, length, request, step)
        last = jnp.maximum(length - 1, 0)
        room = _level_rows(cap, last) - _level_rows(flow, last)
        N = self._terminal_check(params, state, a, term, r, active)
        r, _ = apply(r, N, room)
        state, reply = self._terminal_set(params, state, a, term, r, active)

        def back(carry, xs):
            flows, vins = carry
            i, ra_i = xs
            on = active & (i < length)
            rows = jnp.where(on, ra_i, spare)
            flows = flows.at[rows].set(flows[ra_i] + reply[..., 0])
            vins = vins.at[rows].set(vq.sum_(L, vins[ra_i], reply))
            return (flows, vins), None

        arcs = state["arcs"]
        (flows, vins), _ = jax.lax.scan(
            back,
            (arcs["flow_in"], arcs["vqip_in"]),
            (jnp.arange(self.D), ra.T),
            reverse=True,
        )
        return {**state, "arcs": {"flow_in": flows, "vqip_in": vins}}, reply


# ----------------------------------------------------------------------------
# Distributed calls
# ----------------------------------------------------------------------------
# `cs` is a CallSite; its arrays may be NumPy (static) or traced.


def get_connected(net, routes: Routes, params, state, cs, active):
    """`Node.get_connected` -> dict of (B,) and (B, K) arrays."""
    fa = net.float_accuracy
    arcs = jnp.asarray(cs.arcs)
    valid = jnp.asarray(cs.valid)
    B, K = arcs.shape
    flat = routes.check(
        params, state, arcs.reshape(-1), (active[:, None] & valid).reshape(-1)
    )
    avail_k = flat.reshape(B, K)
    avail_k = jnp.where(valid & (avail_k >= fa), avail_k, 0.0)
    pref = params["arc_preference"][arcs]
    avail = jnp.zeros(B)
    priority = jnp.zeros(B)
    for k in range(K):  # Python's summation order
        avail = jnp.where(valid[:, k], avail + avail_k[:, k], avail)
        priority = jnp.where(
            valid[:, k], priority + avail_k[:, k] * pref[:, k], priority
        )
    return {
        "avail": avail,
        "priority": priority,
        "allocation": avail_k * pref,
        "capacity": avail_k,
    }


def _select(mask, new, old):
    return jax.tree_util.tree_map(lambda a, b: tk._where(mask, a, b), new, old)


def push_distributed(net, params, state, cs, x, active=None, routes=None):
    """`Node.push_distributed(x, of_type, tag)` -> (state, not pushed)."""
    L = net.layout
    fa = net.float_accuracy
    arcs = jnp.asarray(cs.arcs)
    valid = jnp.asarray(cs.valid)
    B, K = arcs.shape
    active = jnp.ones(B, dtype=bool) if active is None else active
    routes = routes or Routes(net, "push", cs.tag, cs.arcs)
    fast = jnp.asarray(cs.fast)
    send = jnp.asarray(cs.fast_send)

    # Fast path: the single arc takes the whole push.
    state, reply = routes.push(params, state, arcs[:, 0], x, active & fast & send)
    fast_out = tk._where(send, reply, x)

    # Loop: share by availability and preference, up to MAXITER rounds.
    loop = active & ~fast
    conn = get_connected(net, routes, params, state, cs, loop)
    over = x[..., 0] > conn["avail"]
    conn = {
        **conn,
        "priority": jnp.where(over, conn["avail"], conn["priority"]),
        "allocation": jnp.where(over[:, None], conn["capacity"], conn["allocation"]),
    }

    def send_arc(k, carry):
        state, not_pushed_, running, amount, conn = carry
        on = running & valid[:, k]
        safe = jnp.where(on & (conn["priority"] != 0), conn["priority"], 1.0)
        alloc = jnp.take_along_axis(conn["allocation"], jnp.full((B, 1), k), 1)[:, 0]
        to_send = vq.v_change(L, not_pushed_, amount * alloc / safe)
        a = jnp.take_along_axis(arcs, jnp.full((B, 1), k), 1)[:, 0]
        state, reply = routes.push(params, state, a, to_send, on)
        sent = vq.extract(L, to_send, reply)
        not_pushed_ = tk._where(on, vq.extract(L, not_pushed_, sent), not_pushed_)
        return state, not_pushed_, running, amount, conn

    def round_(_, carry):
        state, not_pushed_, running, conn = carry
        running = running & (not_pushed_[..., 0] > fa) & (conn["avail"] > fa)
        amount = jnp.minimum(conn["avail"], not_pushed_[..., 0])
        state, not_pushed_, *_ = jax.lax.fori_loop(
            0, K, send_arc, (state, not_pushed_, running, amount, conn)
        )
        new = get_connected(net, routes, params, state, cs, running)
        return state, not_pushed_, running, _select(running, new, conn)

    state, not_pushed_, _, _ = jax.lax.fori_loop(
        0, net.maxiter, round_, (state, x, loop, conn)
    )
    return state, tk._where(fast, fast_out, not_pushed_)


def pull_distributed(net, params, state, cs, request, active=None, routes=None):
    """`Node.pull_distributed({'volume': request}, of_type, tag)` -> (state, pulled)."""
    L = net.layout
    fa = net.float_accuracy
    arcs = jnp.asarray(cs.arcs)
    valid = jnp.asarray(cs.valid)
    B, K = arcs.shape
    active = jnp.ones(B, dtype=bool) if active is None else active
    routes = routes or Routes(net, "pull", cs.tag, cs.arcs)
    fast = jnp.asarray(cs.fast)
    send = jnp.asarray(cs.fast_send)
    zeros = jnp.zeros((B, L.size))

    state, reply = routes.pull(params, state, arcs[:, 0], request, active & fast & send)
    fast_out = tk._where(send, reply, zeros)

    loop = active & ~fast
    conn = get_connected(net, routes, params, state, cs, loop)

    def pull_arc(k, carry):
        state, pulled, running, deficit, conn = carry
        on = running & valid[:, k]
        safe = jnp.where(on & (conn["priority"] != 0), conn["priority"], 1.0)
        alloc = jnp.take_along_axis(conn["allocation"], jnp.full((B, 1), k), 1)[:, 0]
        a = jnp.take_along_axis(arcs, jnp.full((B, 1), k), 1)[:, 0]
        state, received = routes.pull(params, state, a, deficit * alloc / safe, on)
        pulled = tk._where(on, vq.sum_(L, pulled, received), pulled)
        return state, pulled, running, deficit, conn

    def round_(_, carry):
        state, pulled, running, deficit, conn = carry
        running = running & (deficit > fa) & (conn["avail"] > fa)
        state, pulled, *_ = jax.lax.fori_loop(
            0, K, pull_arc, (state, pulled, running, deficit, conn)
        )
        deficit = jnp.where(running, request - pulled[..., 0], deficit)
        new = get_connected(net, routes, params, state, cs, running)
        return state, pulled, running, deficit, _select(running, new, conn)

    state, pulled, *_ = jax.lax.fori_loop(
        0, net.maxiter, round_, (state, zeros, loop, request, conn)
    )
    return state, tk._where(fast, fast_out, pulled)
