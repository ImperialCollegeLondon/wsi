"""The compiled model: every node's orchestration step and the time loop.

`CompiledModel(model)` analyses a WSIMOD model and builds:

- the parameter and state pytrees (Land kernel, network receivers and arcs,
  node state);
- for each orchestration step, its members, its distribution call sites,
  and its levels (see `levels`);
- `step(params, state, t)`, one `Model.run` timestep, and `simulate`, a
  `lax.scan` of it.

See docs/design/compile-phase5.md.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from wsimod.nodes.land import GardenSurface, ImperviousSurface, Land

from . import land as ld
from . import network as nw
from . import nodes as nd
from . import results
from . import tanks as tk
from .frontend import CompileError, analyse
from .nodes import _idx

# Orchestration key -> kernel key, by node class name (WSIMOD's own names:
# ResidentialDemand calls itself "Demand"; foul sewers are Sewers).
KERNEL_CLASS = {
    "FWTW": "FWTW",
    "Demand": "Demand",
    "Land": "Land",
    "Groundwater": "Groundwater",
    "Sewer": "Sewer",
    "WWTW": "WWTW",
    "River": "River",
    "Reservoir": "Reservoir",
}


@dataclass
class Step:
    kind: Tuple[str, str]  # (kernel class, function)
    members: np.ndarray  # (M,) global node indices, in WSIMOD's order
    levels: np.ndarray  # (n_levels, W) positions into members, -1 padding
    sites: Dict[str, nw.CallSite]  # (M, K) per call
    routes: Dict[str, nw.Routes]


# ----------------------------------------------------------------------------
# Levels
# ----------------------------------------------------------------------------


def levels(footprints: List[set]) -> np.ndarray:
    """Level of each member: one more than the highest level of an earlier
    member whose footprint it shares. Members of one level share nothing,
    and every pair that shares keeps its order."""
    owner: Dict = {}
    out = []
    for f in footprints:
        lv = 1 + max((owner[x] for x in f if x in owner), default=-1)
        for x in f:
            owner[x] = lv
        out.append(lv)
    return np.array(out, dtype=int)


def level_table(lv: np.ndarray) -> np.ndarray:
    """(n_levels, W) member positions per level, padded with -1."""
    if len(lv) == 0:
        return np.zeros((0, 1), dtype=int)
    n = lv.max() + 1
    groups = [np.flatnonzero(lv == i) for i in range(n)]
    W = max(len(g) for g in groups)
    table = np.full((n, W), -1, dtype=int)
    for i, g in enumerate(groups):
        table[i, : len(g)] = g
    return table


def _pad(x):
    """x with a spare (zero) row appended."""
    return jnp.concatenate([x, jnp.zeros((1,) + x.shape[1:], x.dtype)])


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------


class CompiledModel:
    def __init__(self, model, dates=None):
        fe = analyse(model, dates=dates)
        self.fe = fe
        s = fe.structure
        self.layout = s.layout
        self.dates = fe.forcing.dates
        self.land = ld.LandModel.from_frontend(fe)
        net, net_params, net_state = nw.build(fe, model)
        self.net = net
        self._check(model)

        # Row index of each node in each group (network groups plus Demand).
        self.local = dict(net.local)
        self.size = {g: len(m) for g, m in net.groups.items()}
        demands = [
            i
            for i, n in enumerate(s.nodes)
            if nw._type_name(model.nodes[n]) == "Demand"
        ]
        self.local["demand"] = np.full(len(s.nodes), -1, dtype=int)
        self.local["demand"][demands] = np.arange(len(demands))
        self.size["demand"] = len(demands)
        self.groups = {**net.groups, "demand": tuple(demands)}

        self._land_rows(model)
        self._forcing_arrays()
        self.steps = [
            self._step(model, st.type_key, st.function, st.nodes) for st in s.schedule
        ]
        self.steps.append(self._step(model, "River", "distribute", s.river_order))

        self.params = {
            "net": net_params,
            "land": jax.tree_util.tree_map(jnp.asarray, self.land.params),
            **self._node_params(model),
        }
        self.state = self.read_state(model)
        self.outputs = results.OutputIndex.build(self, model)
        # Spare rows (where masked members write) are reset every timestep.
        self.spare = jax.tree_util.tree_map(
            lambda x: x[-1], {k: v for k, v in self.state.items() if k != "land"}
        )

    # -- checks ---------------------------------------------------------------

    def _check(self, model):
        problems = []
        for a in model.arcs.values():
            if nw._type_name(a.in_port) == "Sewer" and isinstance(a.out_port, Land):
                problems.append(
                    f"arc {a.name}: Sewer -> Land pushes cannot run in WSIMOD "
                    "(wsimod-bugs.md #7)"
                )
        for n in model.nodes.values():
            if isinstance(n, Land):
                imp = [x for x in n.surfaces if isinstance(x, ImperviousSurface)]
                if len(imp) > 1:
                    problems.append(f"{n.name}: more than one ImperviousSurface")
        rivers = [n for n in model.nodes.values() if nw._type_name(n) == "River"]
        if len({(r.max_temp_lag, r.max_phosphorus_lag) for r in rivers}) > 1:
            problems.append("Rivers with different max_temp_lag/max_phosphorus_lag")
        L = self.layout
        if "nitrate" in L.names:
            need = {
                "temperature",
                "phosphate",
                "org-phosphorus",
                "ammonia",
                "org-nitrogen",
            }
            if rivers and not need <= set(L.names):
                problems.append(f"River biochemistry needs {sorted(need)}")
        if problems:
            raise CompileError(problems)

    # -- structure --------------------------------------------------------------

    def _land_rows(self, model):
        idx = self.land.index
        names = [p[1] for p in idx.lands]
        self.land_row = np.full(len(self.fe.structure.nodes), -1, dtype=int)
        for i, n in enumerate(names):
            self.land_row[self.fe.structure.node_index[n]] = i
        g = {k: i for i, (k, _) in enumerate(ld.GROUPS)}
        imp = idx.surfaces[g["impervious"]]
        self.imp_of_land = np.full(len(names) + 1, len(imp), dtype=int)
        for j, p in enumerate(imp):
            self.imp_of_land[names.index(p[1])] = j
        # Network garden rows -> Land garden rows.
        gardens = idx.surfaces[g["garden"]]
        garden_node = [self.fe.structure.nodes[i] for i in self.net.groups["garden"]]
        self.garden_rows = np.array(
            [next(j for j, p in enumerate(gardens) if p[1] == n) for n in garden_node],
            dtype=int,
        )

    def _forcing_arrays(self):
        f = self.fe.forcing
        T = len(f.dates)
        s = self.fe.structure
        out = {}
        for group, var in (("demand", "temperature"), ("river", "temperature")):
            arr = np.full((self.size[group] + 1, T), np.nan)
            for row, i in enumerate(self.groups[group]):
                key = (("nodes", s.nodes[i]), var)
                if key in f.daily:
                    arr[row] = f.daily[key]
            out[(group, var)] = jnp.asarray(arr)
        self.node_forcing = out
        self.land_forcing = jax.tree_util.tree_map(jnp.asarray, self.land.forcing)

    def _footprint(self, node, sites, pos):
        """Own node, plus the arcs and terminals of every call's routes (the
        UnlimitedDistribution's running total excepted; deviation D9)."""
        net = self.net
        out = {("n", node)}
        spare = len(net.arcs)
        for cs in sites.values():
            t = net.table(cs.direction, cs.tag)
            for a in cs.arcs[pos]:
                if a == spare:
                    continue
                out |= {("a", int(x)) for x in t["arcs"][a, : t["length"][a]]}
                term = int(t["terminal"][a])
                if net.node_type[term] != "UnlimitedDistribution":
                    out.add(("n", term))
        return out

    def _step(self, model, type_key, function, members):
        s = self.fe.structure
        members = np.asarray(members, dtype=int)
        cls = (
            nw._type_name(model.nodes[s.nodes[members[0]]])
            if len(members)
            else type_key
        )
        kind = (KERNEL_CLASS.get(cls, cls), function)
        if kind not in nd.CALLS:
            raise CompileError([f"no kernel for {kind}"])
        names = [s.nodes[i] for i in members]
        sites, routes = {}, {}
        for name, (direction, of_type, tag) in nd.CALLS[kind].items():
            if not len(members):
                continue
            cs = self.net.call_site(names, direction, of_type, tag)
            sites[name] = cs
            routes[name] = nw.Routes(self.net, direction, tag, cs.arcs)
        lv = levels([self._footprint(int(n), sites, k) for k, n in enumerate(members)])
        return Step(kind, members, level_table(lv), sites, routes)

    # -- parameters and state -------------------------------------------------

    def _rows_of(self, model, group):
        s = self.fe.structure
        return [model.nodes[s.nodes[i]] for i in self.groups[group]]

    def _node_params(self, model):
        L = self.layout
        names = L.names

        def arr(values):
            return jnp.asarray(np.array(list(values) + [0.0], dtype=float))

        def vec(dicts):
            rows = [[float(d.get(n, 0.0)) for n in names] for d in dicts]
            return jnp.asarray(np.array(rows + [[0.0] * len(names)], dtype=float))

        def wtw(objs, extra):
            ad = [names[i] for i in _idx(L, L.add)]
            out = {
                "percent_solids": arr(o._percent_solids for o in objs),
                "liquor_multiplier": vec(
                    {k: o._liquor_multiplier.get(k, 0.0) for k in ["volume"] + ad}
                    for o in objs
                ),
                "constant": vec(
                    {k: o.process_parameters[k]["constant"] for k in ad} for o in objs
                ),
                "exponent": vec(
                    {k: o.process_parameters[k]["exponent"] for k in ad} for o in objs
                ),
            }
            out.update({k: arr(f(o) for o in objs) for k, f in extra.items()})
            return out

        P = {
            "wwtw": wtw(self._rows_of(model, "wwtw"), {}),
            "fwtw": wtw(
                self._rows_of(model, "fwtw"),
                {
                    "throughput": lambda o: o.treatment_throughput_capacity,
                    "service_capacity": lambda o: o.service_reservoir_tank.capacity,
                },
            ),
        }
        demands = self._rows_of(model, "demand")
        P["demand"] = {
            k: arr(getattr(o, k) for o in demands)
            for k in (
                "population",
                "per_capita",
                "gardening_efficiency",
                "constant_weighting",
                "constant_temp",
            )
        }
        P["demand"]["pollutant_load"] = vec(o.pollutant_load for o in demands)
        storages = self._rows_of(model, "storage")
        P["groundwater"] = {
            k: arr(float(getattr(o, k, 1.0)) for o in storages)
            for k in ("residence_time", "infiltration_threshold", "infiltration_pct")
        }
        rivers = self._rows_of(model, "river")
        P["river"] = {
            k: arr(getattr(o, k) for o in rivers)
            for k in (
                "width",
                "uptake_PNratio",
                "denpar_w",
                "T_wdays",
                "halfsatINwater",
                "hsatTP",
                "limpppar",
                "prodNpar",
                "prodPpar",
                "muptNpar",
                "muptPpar",
                "max_phosphorus_lag",
            )
        }
        return P

    def _lag_sizes(self, model):
        rivers = self._rows_of(model, "river")
        if not rivers:
            return 1, 1
        return rivers[0].max_temp_lag + 1, rivers[0].max_phosphorus_lag + 1

    def read_state(self, model):
        """The compiled state of a WSIMOD model as it is now (between
        timesteps)."""
        L = self.layout
        names = L.names
        net_state = nw.read_state(self.net, model)

        def vec(dicts):
            rows = [[float(d.get(n, 0.0)) for n in names] for d in dicts]
            return np.array(rows + [[0.0] * len(names)], dtype=float)

        wwtw = self._rows_of(model, "wwtw")
        fwtw = self._rows_of(model, "fwtw")
        rivers = self._rows_of(model, "river")
        nt, npl = self._lag_sizes(model)

        def buffer(lists, n):
            buf = np.zeros((len(lists) + 1, n))
            count = np.zeros(len(lists) + 1, dtype=int)
            for j, x in enumerate(lists):
                if len(x) > n:
                    raise CompileError([f"river lag list longer than {n}"])
                buf[j, : len(x)] = x
                count[j] = len(x)
            return buf, count

        lag_t, n_t = buffer([r.lagged_temperatures for r in rivers], nt)
        lag_p, n_p = buffer([r.lagged_total_phosphorus for r in rivers], npl)
        state = {
            "net": net_state,
            "land": ld.LandReader(model, self.land).read(),
            "wtw": {
                "wwtw": {"liquor": vec(o.liquor for o in wwtw)},
                "fwtw": {
                    "liquor": vec(o.liquor for o in fwtw),
                    "previous_pulled": vec(o.previous_pulled for o in fwtw),
                    "solids": vec(o.solids for o in fwtw),
                },
            },
            "river": {
                "lag_t": lag_t,
                "n_t": n_t,
                "lag_p": lag_p,
                "n_p": n_p,
                "depth": np.array([float(r.current_depth) for r in rivers] + [0.0]),
            },
        }
        return jax.tree_util.tree_map(jnp.asarray, state)

    # -- running --------------------------------------------------------------

    def _ctx(self, step, t):
        forcing = {k: v[:, t] for k, v in self.node_forcing.items()}
        return nd.Ctx(self.net, step.routes, forcing, self.local, self.size)

    def _run_levels(self, step, body, carry):
        table = jnp.asarray(step.levels)
        members = jnp.asarray(step.members)

        def one(i, carry):
            pos = table[i]
            mask = pos >= 0
            p = jnp.maximum(pos, 0)
            sites = {
                name: nw.CallSite(
                    cs.direction,
                    cs.tag,
                    jnp.asarray(cs.arcs)[p],
                    jnp.asarray(cs.valid)[p] & mask[:, None],
                    jnp.asarray(cs.fast)[p],
                    jnp.asarray(cs.fast_send)[p],
                )
                for name, cs in step.sites.items()
            }
            return body(nd.Batch(members[p], mask, sites), carry)

        n = table.shape[0]
        if n == 0:
            return carry
        if n == 1:
            return one(0, carry)
        return jax.lax.fori_loop(0, n, one, carry)

    def _garden_params(self, P):
        gp = P["land"]["garden"]
        cap = ld.derived(GardenSurface, gp)["capacity"]
        rows = self.garden_rows
        return {"capacity": _pad(cap[rows]), "area": _pad(gp["area"][rows])}

    def _demand_step(self, step, P, S, t):
        # The network's garden receivers are the Land kernel's gardens.
        rows = jnp.asarray(self.garden_rows)
        g = dict(S["net"]["garden"])
        for k in ("storage", "evaporation", "precipitation"):
            g[k] = g[k].at[: len(self.garden_rows)].set(S["land"]["garden"][k][rows])
        S = {**S, "net": {**S["net"], "garden": g}}
        P = {**P, "net": {**P["net"], "garden": self._garden_params(P)}}
        ctx = self._ctx(step, t)
        S = self._run_levels(
            step, lambda b, S: nd.demand_create_demand(ctx, P, S, b), S
        )
        land_garden = dict(S["land"]["garden"])
        land_garden["storage"] = (
            land_garden["storage"]
            .at[rows]
            .set(S["net"]["garden"]["storage"][: len(self.garden_rows)])
        )
        return {**S, "land": {**S["land"], "garden": land_garden}}

    def _land_step(self, step, P, S, t):
        L = self.layout
        lm = self.land
        f = ld._forcing_at(self.land_forcing, t)
        surface_land = tuple(jnp.asarray(x) for x in lm.surface_land)
        mid, offers = ld.land_offers(
            lm.index, jnp.asarray(lm.land_order), surface_land, P["land"], S["land"], f
        )
        S = {**S, "land": mid}
        n_land = len(lm.index.lands)
        n_imp = self.imp_of_land[-1]
        sewer_offer = (
            jnp.concatenate(
                [offers["impervious"]["sewer_offer"], jnp.zeros((1, L.size))]
            )
            if n_imp
            else jnp.zeros((1, L.size))
        )
        perc = _pad(offers["land"]["percolation_offer"])
        runoff = _pad(offers["land"]["runoff_offer"])
        offered = _pad(offers["land"]["runoff_offered"])
        land_row = jnp.asarray(self.land_row)
        imp_of_land = jnp.asarray(self.imp_of_land)
        ctx = self._ctx(step, t)
        replies = {
            "sewer": jnp.zeros((n_imp + 1, L.size)),
            "percolation": jnp.zeros((n_land + 1, L.size)),
            "runoff": jnp.zeros((n_land + 1, L.size)),
        }

        def body(b, carry):
            S, rep = carry
            lr = jnp.where(b.mask, land_row[b.nodes], n_land)
            ir = imp_of_land[lr]
            has_imp = ir < n_imp
            S, r1 = nd._push(ctx, P, S, b, "sewer", sewer_offer[ir], has_imp)
            S, r2 = nd._push(ctx, P, S, b, "percolation", perc[lr])
            S, r3 = nd._push(ctx, P, S, b, "runoff", runoff[lr], offered[lr])
            rep = {
                "sewer": rep["sewer"]
                .at[jnp.where(has_imp & b.mask, ir, n_imp)]
                .set(r1),
                "percolation": rep["percolation"].at[lr].set(r2),
                "runoff": rep["runoff"].at[lr].set(r3),
            }
            return S, rep

        S, rep = self._run_levels(step, body, (S, replies))
        ext = {
            "sewer_reply": rep["sewer"][:n_imp],
            "percolation_reply": rep["percolation"][:n_land],
            "runoff_reply": rep["runoff"][:n_land],
        }
        land = ld.land_apply_replies(lm.index, S["land"], offers, ext)
        records = {k: o["record"] for k, o in offers.items() if "record" in o}
        return {**S, "land": land}, records

    def _end_timestep(self, S):
        L = self.layout
        net = dict(S["net"])
        net["arcs"] = jax.tree_util.tree_map(jnp.zeros_like, net["arcs"])
        net["sewer"] = tk.queue_end_timestep(L, net["sewer"])
        net["wwtw"] = {
            **net["wwtw"],
            "current_input": jnp.zeros_like(net["wwtw"]["current_input"]),
        }
        fw = net["fwtw"]
        net["fwtw"] = {**fw, "total_pulled": jnp.zeros_like(fw["total_pulled"])}
        net["unlimited"] = {"supplied": jnp.zeros_like(net["unlimited"]["supplied"])}
        wtw = S["wtw"]
        wtw = {**wtw, "fwtw": {**wtw["fwtw"], "previous_pulled": fw["total_pulled"]}}
        # Keep the network's view of the gardens equal to the Land kernel's.
        rows = jnp.asarray(self.garden_rows)
        g = dict(net["garden"])
        for k in ("storage", "evaporation", "precipitation"):
            g[k] = g[k].at[: len(self.garden_rows)].set(S["land"]["garden"][k][rows])
        net["garden"] = g
        S = {**S, "net": net, "wtw": wtw}
        reset = jax.tree_util.tree_map(
            lambda x, v: x.at[-1].set(v),
            {k: v for k, v in S.items() if k != "land"},
            self.spare,
        )
        return {**S, **reset}

    def step(self, P, S, t):
        """One timestep -> (state, records).

        Records are what `Model.run` records, before `end_timestep`: every
        arc's `vqip_out` ("flows"), every tank's storage ("tanks") and every
        surface's storage and trackers ("surfaces").
        """
        surface_records = {}
        nitrate = "nitrate" in self.layout.names
        for step in self.steps:
            kind = step.kind
            if kind == ("Land", "run"):
                S, surface_records = self._land_step(step, P, S, t)
            elif kind == ("Demand", "create_demand"):
                S = self._demand_step(step, P, S, t)
            elif kind == ("Land", "apply_irrigation"):
                continue  # no IrrigationSurfaces (checked by the frontend)
            elif kind == ("River", "calculate_discharge") and not nitrate:
                continue
            else:
                kernel = nd.KERNELS[kind]
                ctx = self._ctx(step, t)
                S = self._run_levels(
                    step, lambda b, S, k=kernel, c=ctx: k(c, P, S, b), S
                )
        net = S["net"]
        records = {
            "flows": net["arcs"]["vqip_in"][:-1],
            "tanks": {
                "storage": net["storage"]["storage"][:-1],
                "river": net["river"]["storage"][:-1],
                "sewer": net["sewer"]["storage"][:-1],
                "wwtw": net["wwtw"]["stormwater"][:-1],
                "fwtw": net["fwtw"]["service"][:-1],
                "land": S["land"]["land"]["tanks"],
            },
            "surfaces": {
                key: {
                    "storage": S["land"][key]["storage"],
                    **surface_records.get(key, {}),
                }
                for key, _ in ld.GROUPS
            },
        }
        return self._end_timestep(S), records

    def step_fn(self):
        return jax.jit(self.step)

    def simulate(self, params=None, state=None, start=0, n_steps=None):
        """Run from `state` (default: the model's state when compiled) for
        `n_steps` timesteps from date index `start` (default: to the last
        date) -> `Results`."""
        params = self.params if params is None else params
        state = self.state if state is None else state
        n = len(self.dates) - start if n_steps is None else n_steps
        if not hasattr(self, "_simulate"):
            self._simulate = self.simulate_fn()
        final, records = self._simulate(params, state, jnp.arange(start, start + n))
        return Results(self, params, final, records, self.dates[start : start + n])

    def simulate_fn(self):
        """jit `(params, state, ts) -> (final state, records)`; each record
        gains a leading time axis."""

        def run(P, S, ts):
            def body(S, t):
                return self.step(P, S, t)

            return jax.lax.scan(body, S, ts)

        return jax.jit(run)


# ----------------------------------------------------------------------------
# Write-back
# ----------------------------------------------------------------------------


def _vqip(names, row):
    return {n: float(v) for n, v in zip(names, row)}


def write_back(cm: CompiledModel, model, state):
    """Put a compiled state (between timesteps) into the WSIMOD objects, so
    the model can be inspected or run on in Python. The inverse of
    `CompiledModel.read_state`; trackers are left as `end_timestep` leaves
    them."""
    names = cm.layout.names
    S = jax.tree_util.tree_map(np.asarray, state)
    s = cm.fe.structure
    net, n_state = cm.net, S["net"]

    def objs(group):
        return [model.nodes[s.nodes[i]] for i in cm.groups[group]]

    for j, node in enumerate(objs("storage")):
        node.tank.storage = _vqip(names, n_state["storage"]["storage"][j])
    for j, node in enumerate(objs("river")):
        node.tank.storage = _vqip(names, n_state["river"]["storage"][j])
    for j, node in enumerate(objs("sewer")):
        tank, sw = node.sewer_tank, n_state["sewer"]
        tank.storage = _vqip(names, sw["storage"][j])
        tank.active_storage = _vqip(names, sw["active"][j])
        arc = tank.internal_arc
        keys = [int(k) for k in np.flatnonzero(sw["present"][j])]
        arc.queue = {k: _vqip(names, sw["queue"][j, k]) for k in keys}
        arc.max_travel = max([arc.max_travel] + keys)
        arc.flow_in = float(sw["flow_in"][j])
    for j, node in enumerate(objs("wwtw")):
        w = n_state["wwtw"]
        node.current_input = _vqip(names, w["current_input"][j])
        node.stormwater_tank.storage = _vqip(names, w["stormwater"][j])
        node.treated = _vqip(names, w["treated"][j])
        node.liquor = _vqip(names, S["wtw"]["wwtw"]["liquor"][j])
    for j, node in enumerate(objs("fwtw")):
        f = n_state["fwtw"]
        node.service_reservoir_tank.storage = _vqip(names, f["service"][j])
        node.total_pulled = _vqip(names, f["total_pulled"][j])
        own = S["wtw"]["fwtw"]
        node.liquor = _vqip(names, own["liquor"][j])
        node.previous_pulled = _vqip(names, own["previous_pulled"][j])
        node.solids = _vqip(names, own["solids"][j])
    for j, node in enumerate(objs("unlimited")):
        node.supplied = _vqip(names, n_state["unlimited"]["supplied"][j])
    rv = S["river"]
    for j, node in enumerate(objs("river")):
        node.lagged_temperatures = [float(x) for x in rv["lag_t"][j, : rv["n_t"][j]]]
        node.lagged_total_phosphorus = [
            float(x) for x in rv["lag_p"][j, : rv["n_p"][j]]
        ]
        node.current_depth = float(rv["depth"][j])
    for a, name in enumerate(net.arcs):
        arc = model.arcs[name]
        arc.flow_in = arc.flow_out = float(n_state["arcs"]["flow_in"][a])
        arc.vqip_in = _vqip(names, n_state["arcs"]["vqip_in"][a])
        arc.vqip_out = arc.vqip_in

    # Land
    land = S["land"]
    for (key, _), paths in zip(ld.GROUPS, cm.land.index.surfaces):
        g = land[key]
        for row, p in enumerate(paths):
            surface = model.nodes[p[1]].surfaces[p[3]]
            surface.storage = _vqip(names, g["storage"][row])
            if "pools" in g:
                for k, pool in enumerate(ld.POOLS):
                    store = getattr(surface.nutrient_pool, pool)
                    store.storage.update(
                        {x: float(g["pools"][row, k, i]) for i, x in enumerate("NP")}
                    )
                das = float(g["days_after_sow"][row])
                surface.days_after_sow = None if das < 0 else int(das)
                surface.crop_cover = float(g["crop_cover"][row])
                surface.ground_cover = float(g["ground_cover"][row])
            if key == "garden":
                surface.evaporation = _vqip(names, g["evaporation"][row])
                surface.precipitation = _vqip(names, g["precipitation"][row])
    for row, p in enumerate(cm.land.index.lands):
        node = model.nodes[p[1]]
        for k, tank in enumerate(ld.LAND_TANKS):
            getattr(node, tank).storage = _vqip(names, land["land"]["tanks"][row, k])

    # end_timestep leaves every tank's storage_ equal to its storage.
    for node in model.nodes.values():
        for value in node.__dict__.values():
            if hasattr(value, "storage_") and hasattr(value, "storage"):
                value.storage_ = dict(value.storage)
        for surface in getattr(node, "surfaces", []):
            surface.storage_ = dict(surface.storage)


@dataclass
class Results:
    """One run: the final state and the records (each with a time axis)."""

    model: CompiledModel
    params: Dict
    state: Dict
    records: Dict
    dates: object

    def to_wsimod(self, record_tanks=None, record_surfaces=None, record_all=True):
        """(flows, tanks, surfaces) DataFrames, as `Model.run` returns them."""
        return results.to_wsimod(
            self.model,
            self.records,
            self.params,
            self.dates,
            record_tanks,
            record_surfaces,
            record_all,
        )

    def write_back(self, model):
        """Put the final state into the WSIMOD model's objects."""
        write_back(self.model, model, self.state)
