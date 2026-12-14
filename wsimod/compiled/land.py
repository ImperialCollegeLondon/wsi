"""Land kernel: surfaces, their nutrient pools and Land's residence tanks.

One timestep of `Land.run` for every Land node at once, vectorised by
surface class. Each function reproduces the WSIMOD method named in its
docstring: the same floating-point operations in the same order, with each
Python branch a `jnp.where` (unused branches are guarded so they can't
produce NaN values or gradients).

Interactions with other nodes are inputs (`externals`), because they are
decided by distribution (phase 4):

- `sewer_reply`: per ImperviousSurface, the VQIP its runoff push to sewers
  returned unaccepted (`ImperviousSurface.push_to_sewers`);
- `percolation_reply`, `runoff_reply`: per Land, what its pushes to
  groundwater and to rivers/nodes returned (`Land.run`).

Garden irrigation arrives before `Land.run` (Demand runs first) and is a
plain forced push; `garden_irrigation_demand` gives the push check that
Demand queries.

Water reaches Land's residence tanks from its surfaces in WSIMOD's surface
order (a loop over surface positions, vectorised over Lands), so sums are
in the same order as WSIMOD's.
"""

from dataclasses import dataclass
from math import ceil, log2
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from wsimod.core import constants as C
from wsimod.nodes.land import (
    GardenSurface,
    GrowingSurface,
    ImperviousSurface,
    Land,
    PerviousSurface,
)
from wsimod.nodes.nutrient_pool import NutrientPool

from . import registry
from . import tanks as tk
from . import vqip as vq
from .capture import Path
from .frontend import Frontend
from .layout import VQIPLayout

# Surface groups, in a fixed order. Growing and Garden share a kernel.
GROUPS = (
    ("impervious", ImperviousSurface),
    ("pervious", PerviousSurface),
    ("growing", GrowingSurface),
    ("garden", GardenSurface),
)
GROUP_ID = {key: i for i, (key, _) in enumerate(GROUPS)}

# NutrientPool children, in NutrientPool.pools order.
POOLS = (
    "fast_pool",
    "humus_pool",
    "dissolved_inorganic_pool",
    "dissolved_organic_pool",
    "adsorbed_inorganic_pool",
)
FAST, HUMUS, DIN, DON, ADS = range(5)
N, P = 0, 1

LAND_TANKS = ("surface_runoff", "subsurface_runoff", "percolation")
SR, SS, PC = range(3)

LAND_VARS = ("precipitation", "et0", "temperature")
SURFACE_VARS = tuple(
    f"{p}-{s}"
    for p in ("nhx", "noy", "srp")
    for s in ("dry", "wet", "fertiliser", "manure")
)

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


class Pol:
    """Read/write named pollutants of VQIP arrays; absent names read as 0
    and writes to them are dropped (as WSIMOD drops unknown keys)."""

    def __init__(self, layout: VQIPLayout):
        self.layout = layout
        self.i = {n: layout.index(n) for n in layout.names}

    def get(self, S, name):
        i = self.i.get(name)
        return S[..., i] if i is not None else jnp.zeros(S.shape[:-1])

    def set(self, S, name, value):
        i = self.i.get(name)
        return S.at[..., i].set(value) if i is not None else S

    def add(self, S, name, value):
        i = self.i.get(name)
        return S.at[..., i].add(value) if i is not None else S


def _where(mask, a, b):
    """where() broadcasting a per-store mask over trailing axes."""
    mask = jnp.asarray(mask)
    a, b = jnp.asarray(a), jnp.asarray(b)
    extra = max(a.ndim, b.ndim) - mask.ndim
    return jnp.where(mask.reshape(mask.shape + (1,) * extra), a, b)


def _div(num, den):
    """num / den where den != 0, else 0 (WSIMOD would raise there)."""
    ok = den != 0
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), 0.0)


def _pow(base, exponent, ok):
    """base ** exponent where ok, else 0, with a guarded base."""
    return jnp.where(ok, jnp.power(jnp.where(ok, base, 1.0), exponent), 0.0)


def with_volume(layout, v):
    """`v_change_vqip(empty_vqip(), v)`: volume v, everything else 0."""
    v = jnp.asarray(v, dtype=float)
    return jnp.zeros(v.shape + (layout.size,)).at[..., 0].set(v)


# ----------------------------------------------------------------------------
# Tank operations (Tank methods, vectorised over stores; see tanks.py)
# ----------------------------------------------------------------------------


def push(layout, S, x):
    """`Tank.push_storage(x, force=True)`."""
    return vq.sum_(layout, S, x)


pull = tk.pull_storage
evaporate = tk.evaporate
pull_pollutants = tk.pull_pollutants
pull_outflow = tk.pull_outflow


def excess_volume(layout, S, capacity):
    """`Tank.get_excess()['volume']`."""
    return tk.get_excess(layout, S, capacity)[..., 0]


def pool_extract(pool, request):
    """`NutrientStore.extract(request)` -> (pool, extracted)."""
    got = jnp.minimum(pool, request)
    return pool - got, got


# ----------------------------------------------------------------------------
# Exact quick_interp
# ----------------------------------------------------------------------------


def quick_interp(x, xp, yp, n):
    """`GrowingSurface.quick_interp`, including its behaviour on unsorted xp.

    Reproduces `bisect_left`'s exact search path on each row's first n
    entries (WSIMOD's crop calendars are often unsorted), and Python's
    `xp[-1]` when the insertion point is 0.
    """
    xp = jnp.asarray(xp)
    yp = jnp.asarray(yp)
    n = jnp.asarray(n)
    lo = jnp.zeros(xp.shape[:-1], dtype=int)
    hi = n.astype(int)
    for _ in range(ceil(log2(xp.shape[-1] + 1)) + 1):
        active = lo < hi
        mid = (lo + hi) // 2
        go_right = jnp.take_along_axis(xp, mid[..., None], -1)[..., 0] < x
        lo = jnp.where(active & go_right, mid + 1, lo)
        hi = jnp.where(active & ~go_right, mid, hi)
    left = jnp.mod(lo - 1, n)
    right = jnp.minimum(lo, n - 1)

    def at(a, i):
        return jnp.take_along_axis(a, i[..., None], -1)[..., 0]

    x_left, x_right = at(xp, left), at(xp, right)
    y_left, y_right = at(yp, left), at(yp, right)
    return y_left + _div((y_right - y_left) * (x - x_left), x_right - x_left)


# ----------------------------------------------------------------------------
# Static description and initial values
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class LandIndex:
    """Static structure of all Land nodes (hashable parts only)."""

    layout: VQIPLayout
    float_accuracy: float
    nitrate: bool  # nitrate is a pollutant: nutrient processes run
    lands: Tuple[Path, ...]
    surfaces: Tuple[Tuple[Path, ...], ...]  # per group, in GROUPS order
    max_nr_iter: int  # adsorption Newton-Raphson iterations (max over surfaces)


def _stack(values, paths, attr, default=None):
    arrays = [np.asarray(values[(*p, attr)]) for p in paths]
    if not arrays:
        return np.zeros((0,)) if default is None else default
    return np.stack(arrays)


def _nutrient(values, meta, paths, attr):
    """{'N': (n,), 'P': (n,)} from captured NUTRIENT values."""
    out = {"N": [], "P": []}
    for p in paths:
        keys = meta[(*p, attr)].keys
        arr = np.asarray(values[(*p, attr)])
        for k in ("N", "P"):
            out[k].append(arr[keys.index(k)])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def _padded(values, paths, attr):
    rows = [np.asarray(values[(*p, attr)], dtype=float) for p in paths]
    width = max([len(r) for r in rows] + [1])
    out = np.full((len(rows), width), np.inf)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out, np.array([len(r) for r in rows], dtype=int)


def _pollutant_load(layout, values, meta, paths):
    """Surface pollutant_load dicts as (n, L) arrays (missing keys 0)."""
    out = np.zeros((len(paths), layout.size))
    has = np.zeros(len(paths), dtype=bool)
    for i, p in enumerate(paths):
        keys = meta[(*p, "pollutant_load")].keys
        arr = np.asarray(values[(*p, "pollutant_load")])
        has[i] = len(keys) > 0
        for k, v in zip(keys, arr):
            if k in layout.names and k != "volume":
                out[i, layout.index(k)] = v
    return out, has


@dataclass
class LandModel:
    """Land nodes of one model as arrays, with jit-able step functions."""

    index: LandIndex
    params: Dict  # pytree of independent parameters (derived in the kernel)
    state: Dict  # pytree of state
    forcing: Dict  # pytree of per-timestep arrays
    land_order: np.ndarray  # (n_land, K, 2): (group, index) of each surface
    surface_land: Tuple[np.ndarray, ...]  # per group: land index per surface

    @classmethod
    def from_frontend(cls, fe: Frontend) -> "LandModel":
        s = fe.structure
        layout = s.layout
        pvals, pmeta = fe.params
        svals, smeta = fe.state
        lands = tuple(s.groups.get(Land, ()))
        land_pos = {p: i for i, p in enumerate(lands)}
        surfaces = tuple(tuple(s.groups.get(c, ())) for _, c in GROUPS)
        surface_land = tuple(
            np.array([land_pos[p[:2]] for p in paths], dtype=int) for paths in surfaces
        )
        # Surface order per Land, as (group, index within group).
        where_is = {
            p: (g, i) for g, paths in enumerate(surfaces) for i, p in enumerate(paths)
        }
        per_land = [
            [where_is[sp] for _, _, sp in s.surfaces if sp[:2] == lp] for lp in lands
        ]
        K = max([len(x) for x in per_land] + [1])
        land_order = np.full((len(lands), K, 2), -1, dtype=int)
        for i, entries in enumerate(per_land):
            land_order[i, : len(entries)] = entries

        nr_iter = 1
        params = {}
        for (key, klass), paths in zip(GROUPS, surfaces):
            spec = registry.REGISTRY[klass]
            gp = {}
            for name, kind in spec.all_params.items():
                if kind == registry.FLOAT:
                    gp[name] = _stack(pvals, paths, name)
            load, has_load = _pollutant_load(layout, pvals, pmeta, paths)
            gp["pollutant_load"] = load
            static = {"has_load": has_load}
            if key in ("growing", "garden"):
                for name in ("crop_factor_stages", "crop_factor_stage_dates"):
                    gp[name], gp[name + "_n"] = _padded(pvals, paths, name)
                pool_paths = [(*p, "nutrient_pool") for p in paths]
                pspec = registry.REGISTRY[NutrientPool]
                pool = {}
                for name, kind in pspec.params.items():
                    if kind == registry.NUTRIENT:
                        pool[name] = _nutrient(pvals, pmeta, pool_paths, name)
                    else:
                        pool[name] = _stack(pvals, pool_paths, name)
                gp["pool"] = pool
                maxiter = np.array(
                    [s.settings[p]["adsorption_nr_maxiter"] for p in paths], dtype=float
                )
                gp["adsorption_nr_maxiter"] = maxiter
                nr_iter = max([nr_iter] + [int(x) for x in maxiter])
            gp["static"] = static
            params[key] = gp

        params["land"] = {
            "residence_time": (
                np.stack(
                    [
                        np.array(
                            [
                                pvals[(*lp, tank, "residence_time")]
                                for tank in LAND_TANKS
                            ]
                        )
                        for lp in lands
                    ]
                )
                if lands
                else np.zeros((0, 3))
            )
        }
        index = LandIndex(
            layout=layout,
            float_accuracy=s.float_accuracy,
            nitrate="nitrate" in layout.names,
            lands=lands,
            surfaces=surfaces,
            max_nr_iter=nr_iter,
        )
        forcing = _forcing(fe, lands, surfaces)
        model = cls(index, params, None, forcing, land_order, surface_land)
        model.params = jax.tree_util.tree_map(jnp.asarray, model.params)
        model.state = model.state_from(svals, smeta)
        return model

    def state_from(self, values, meta):
        """The state pytree from captured values (`capture` / `capture_objects`)."""
        layout = self.index.layout
        state = {}
        for (key, _), paths in zip(GROUPS, self.index.surfaces):
            gs = {
                "storage": _stack(values, paths, "storage", np.zeros((0, layout.size)))
            }
            if key in ("growing", "garden"):
                gs["pools"] = (
                    np.stack(
                        [
                            np.stack(
                                [
                                    _nutrient_arr(
                                        values, meta, (*p, "nutrient_pool", name)
                                    )
                                    for name in POOLS
                                ]
                            )
                            for p in paths
                        ]
                    )
                    if paths
                    else np.zeros((0, len(POOLS), 2))
                )
                for name in ("days_after_sow", "crop_cover", "ground_cover"):
                    gs[name] = _stack(values, paths, name)
            if key == "garden":
                for name in ("evaporation", "precipitation"):
                    gs[name] = _stack(values, paths, name, np.zeros((0, layout.size)))
            state[key] = gs
        lands = self.index.lands
        state["land"] = {
            "tanks": (
                np.stack(
                    [
                        np.stack([values[(*lp, t, "storage")] for t in LAND_TANKS])
                        for lp in lands
                    ]
                )
                if lands
                else np.zeros((0, len(LAND_TANKS), layout.size))
            )
        }
        return jax.tree_util.tree_map(jnp.asarray, state)

    # ------------------------------------------------------------------
    # Conversion back to captured-value paths (for tests and write-back)
    # ------------------------------------------------------------------

    def state_paths(self, state) -> Dict[Path, np.ndarray]:
        out = {}
        for (key, _), paths in zip(GROUPS, self.index.surfaces):
            gs = jax.tree_util.tree_map(np.asarray, state[key])
            for i, p in enumerate(paths):
                out[(*p, "storage")] = gs["storage"][i]
                if key in ("growing", "garden"):
                    for name in ("days_after_sow", "crop_cover", "ground_cover"):
                        out[(*p, name)] = gs[name][i]
                    for j, pool_name in enumerate(POOLS):
                        out[(*p, "nutrient_pool", pool_name, "storage")] = gs["pools"][
                            i, j
                        ]
                if key == "garden":
                    out[(*p, "evaporation")] = gs["evaporation"][i]
                    out[(*p, "precipitation")] = gs["precipitation"][i]
        tanks = np.asarray(state["land"]["tanks"])
        for i, lp in enumerate(self.index.lands):
            for j, tank in enumerate(LAND_TANKS):
                out[(*lp, tank, "storage")] = tanks[i, j]
        return out

    def forcing_at(self, t: int):
        """The per-timestep slice of the forcing pytree."""
        return _forcing_at(self.forcing, t)

    def step_fn(self):
        """jit-compiled `(params, state, forcing_t, externals) -> (state, out)`."""
        idx = self.index
        order = jnp.asarray(self.land_order)
        surface_land = tuple(jnp.asarray(x) for x in self.surface_land)

        def step(params, state, forcing_t, externals):
            return land_run(
                idx, order, surface_land, params, state, forcing_t, externals
            )

        return jax.jit(step)

    def step_at_fn(self, batched=False):
        """jit-compiled `(params, state, t, externals) -> (state, out)`.

        The forcing is looked up at timestep `t` (which may be traced). With
        `batched`, state, t and externals have a leading axis of independent
        steps (params are shared).
        """
        idx = self.index
        order = jnp.asarray(self.land_order)
        surface_land = tuple(jnp.asarray(x) for x in self.surface_land)
        forcing = jax.tree_util.tree_map(jnp.asarray, self.forcing)

        def step(params, state, t, externals):
            f = _forcing_at(forcing, t)
            return land_run(idx, order, surface_land, params, state, f, externals)

        if batched:
            step = jax.vmap(step, in_axes=(None, 0, 0, 0))
        return jax.jit(step)


class LandReader:
    """Reads every Land's state from live WSIMOD objects into the layout of
    `LandModel.state` (NumPy arrays), much faster than `capture`."""

    def __init__(self, model, lm: LandModel):
        self.names = lm.index.layout.names
        self.surfaces = {
            key: [model.nodes[p[1]].surfaces[p[3]] for p in paths]
            for (key, _), paths in zip(GROUPS, lm.index.surfaces)
        }
        self.lands = [model.nodes[p[1]] for p in lm.index.lands]

    def vqips(self, dicts):
        names = self.names
        out = np.array([[d.get(n, 0.0) for n in names] for d in dicts], dtype=float)
        return out.reshape(len(dicts), len(names))

    def read(self):
        state = {}
        for key, objs in self.surfaces.items():
            gs = {"storage": self.vqips([s.storage for s in objs])}
            if key in ("growing", "garden"):
                gs["pools"] = np.array(
                    [
                        [
                            [
                                getattr(s.nutrient_pool, pool).storage[x]
                                for x in ("N", "P")
                            ]
                            for pool in POOLS
                        ]
                        for s in objs
                    ],
                    dtype=float,
                ).reshape(len(objs), len(POOLS), 2)
                gs["days_after_sow"] = np.array(
                    [
                        -1.0 if s.days_after_sow is None else float(s.days_after_sow)
                        for s in objs
                    ]
                )
                gs["crop_cover"] = np.array([float(s.crop_cover) for s in objs])
                gs["ground_cover"] = np.array([float(s.ground_cover) for s in objs])
            if key == "garden":
                for name in ("evaporation", "precipitation"):
                    gs[name] = self.vqips([getattr(s, name) for s in objs])
            state[key] = gs
        tanks = self.vqips(
            [getattr(n, t).storage for n in self.lands for t in LAND_TANKS]
        )
        state["land"] = {
            "tanks": tanks.reshape(len(self.lands), len(LAND_TANKS), len(self.names))
        }
        return state


def _forcing_at(f, t):
    m = f["month_index"][t]
    return {
        "land": {v: f["land"][v][t] for v in LAND_VARS},
        "surface": {
            key: {v: f["surface"][key][v][m] for v in SURFACE_VARS} for key, _ in GROUPS
        },
        "has_data": f["has_data"],
        "doy": f["doy"][t],
        "leap": f["leap"][t],
    }


def _nutrient_arr(values, meta, path):
    keys = meta[(*path, "storage")].keys
    arr = np.asarray(values[(*path, "storage")])
    return np.array([arr[keys.index("N")], arr[keys.index("P")]])


def _forcing(fe: Frontend, lands, surfaces):
    f = fe.forcing
    T = len(f.dates)
    out = {
        "land": {
            v: (
                np.stack([f.daily.get((lp, v), np.full(T, np.nan)) for lp in lands], -1)
                if lands
                else np.zeros((T, 0))
            )
            for v in LAND_VARS
        },
        "surface": {},
        "has_data": {},
        "month_index": np.asarray(f.month_index),
        "doy": np.array([d.dayofyear for d in f.dates], dtype=float),
        "leap": np.array([d.is_leap_year for d in f.dates], dtype=bool),
    }
    M = len(f.months)
    for (key, _), paths in zip(GROUPS, surfaces):
        out["surface"][key] = {
            v: (
                np.stack([f.monthly.get((p, v), np.zeros(M)) for p in paths], -1)
                if paths
                else np.zeros((M, 0))
            )
            for v in SURFACE_VARS
        }
        out["has_data"][key] = np.array(
            [(p, "nhx-dry") in f.monthly for p in paths], dtype=bool
        )
    return out


# ----------------------------------------------------------------------------
# Derived parameters
# ----------------------------------------------------------------------------


def derived(klass, gp):
    """A group's derived parameters, from the spec formulas (registry)."""
    spec = registry.REGISTRY[klass]

    def lookup(name):
        return gp[name]

    out = registry.evaluate_derived(spec, lookup)
    for name in ("harvest_sow_calendar", "ground_cover_stages", "crop_cover_stages"):
        if name in out:
            out[name] = jnp.stack(jnp.broadcast_arrays(*out[name]), -1)
    return out


def derived_pool(pool):
    spec = registry.REGISTRY[NutrientPool]
    return registry.evaluate_derived(spec, lambda n: pool[n])


# ----------------------------------------------------------------------------
# Surfaces
# ----------------------------------------------------------------------------


def deposition_vqip(pol, layout, nhx, noy, srp, shape):
    v = jnp.zeros(shape + (layout.size,))
    v = pol.set(v, "ammonia", nhx)
    v = pol.set(v, "nitrate", noy)
    return pol.set(v, "phosphate", srp)


def simple_deposition(layout, pol, S, load, area, has_load):
    """`Surface.simple_deposition`."""
    add = jnp.zeros(layout.size, dtype=bool).at[layout.add].set(True)
    pollution = jnp.where(add, load * area[..., None], load).at[..., 0].set(0.0)
    return _where(has_load, push(layout, S, pollution), S)


def ihacres(layout, pol, S, pools, pull_fn, precip, et0_coefficient, et0, temp, g):
    """`PerviousSurface.ihacres` -> (S, pools, flows).

    `pull_fn(S, pools, request)` is the class's pull_storage.
    """
    area = g["area"]
    precipitation_depth = precip
    evaporation_depth = et0 * et0_coefficient
    infiltrated = jnp.minimum(precipitation_depth, g["infiltration_capacity"])
    infiltration_excess = jnp.maximum(precipitation_depth - infiltrated, 0.0)
    cmd = excess_volume(layout, S, g["capacity"]) / area
    evaporation = evaporation_depth * jnp.minimum(
        1.0, jnp.exp(2 * (1 - cmd / (g["depth"] - g["wilting_point_m"])))
    )
    outflow = infiltrated * (
        1
        - jnp.minimum(
            1.0, jnp.power(cmd / (g["depth"] - g["field_capacity_m"]), g["ihacres_p"])
        )
    )
    evaporation = jnp.minimum(evaporation, precipitation_depth + S[..., 0] / area)
    surface = outflow * g["surface_coefficient"] * area
    percolation = (
        outflow * (1 - g["surface_coefficient"]) * g["percolation_coefficient"] * area
    )
    subsurface_flow = (
        outflow * (1 - g["surface_coefficient"]) * g["subsurface_coefficient"] * area
    )
    tank_recharge = (infiltrated - evaporation - outflow) * area
    infiltration_excess = infiltration_excess * area
    infiltration_excess = infiltration_excess + surface
    evaporation = evaporation * area
    precipitation = precipitation_depth * area
    total = tank_recharge + subsurface_flow + percolation

    positive = total > 0
    # total > 0: water enters the soil tank, then flows are pulled from it.
    x = pol.set(with_volume(layout, total), "temperature", temp)
    S1 = push(layout, S, x)
    S1, pools1, ssf = pull_fn(S1, pools, subsurface_flow)
    S1, pools1, perc = pull_fn(S1, pools1, percolation)
    # Otherwise the deficit is evaporated from the tank.
    S2, _ = evaporate(layout, S, -total)

    S = _where(positive, S1, S2)
    if pools is not None:
        pools = _where(positive, pools1, pools)
    ssf = _where(positive, ssf, 0.0)
    perc = _where(positive, perc, 0.0)
    ie = pol.set(with_volume(layout, infiltration_excess), "temperature", temp)
    flows = {
        "infiltration_excess": ie,
        "subsurface_flow": ssf,
        "percolation": perc,
        "evaporation": with_volume(layout, evaporation),
        "precipitation": with_volume(layout, precipitation),
        "tank_recharge": tank_recharge,
    }
    return S, pools, flows


def _record(route, flows, et0_coefficient):
    """The volumes `Model.run` records for a pervious-type surface."""
    return {
        "percolation": route["percolation"][..., 0],
        "subsurface_r": route["subsurface_flow"][..., 0],
        "surface_r": route["infiltration_excess"][..., 0],
        "evaporation": flows["evaporation"][..., 0],
        "precipitation": flows["precipitation"][..., 0],
        "tank_recharge": flows["tank_recharge"],
        "et0_coef": et0_coefficient,
    }


def soil_temperature(pol, S, air_temperature, g):
    """`PerviousSurface.calculate_soil_temperature`."""
    auto = pol.get(S, "temperature") * g["soil_temp_w_prev"]
    air = air_temperature * g["soil_temp_w_air"]
    total_weight = g["soil_temp_w_air"] + g["soil_temp_w_deep"] + g["soil_temp_w_prev"]
    value = (auto + air + g["soil_temp_deep"] * g["soil_temp_w_deep"]) / total_weight
    return pol.set(S, "temperature", value)


def impervious_step(layout, pol, gp, gs, f, ext, has_data):
    """`Surface.run` for ImperviousSurface."""
    g = {**gp, **derived(ImperviousSurface, gp)}
    S = gs["storage"]
    area = g["area"]
    shape = area.shape
    m = f["surface"]["impervious"]
    precip, et0, temp = f["precip"], f["et0"], f["temp"]

    # atmospheric_deposition, precipitation_deposition (if nhx-dry data)
    dry = deposition_vqip(
        pol,
        layout,
        m["nhx-dry"] * area,
        m["noy-dry"] * area,
        m["srp-dry"] * area,
        shape,
    )
    wet = deposition_vqip(
        pol,
        layout,
        m["nhx-wet"] * area,
        m["noy-wet"] * area,
        m["srp-wet"] * area,
        shape,
    )
    S = _where(has_data, push(layout, push(layout, S, dry), wet), S)
    # simple_deposition (if pollutant_load)
    S = simple_deposition(
        layout, pol, S, gp["pollutant_load"], area, gp["static"]["has_load"]
    )

    # precipitation_evaporation
    evaporation_depth = et0 * g["et0_to_e"]
    dry_day = precip < evaporation_depth
    from_pores = (evaporation_depth - precip) * area
    S_dry, evaporated = evaporate(layout, S, from_pores)
    net = (precip - evaporation_depth) * area
    x = pol.set(with_volume(layout, net), "temperature", temp)
    S_wet = push(layout, S, x)
    S = _where(dry_day, S_dry, S_wet)
    record = {
        "evaporation": jnp.where(
            dry_day, evaporated + precip * area, evaporation_depth * area
        ),
        "precipitation": precip * area,
    }

    # push_to_sewers: runoff above capacity is offered; the reply returns
    # (in land_apply_replies).
    ponded = jnp.maximum(S[..., 0] - g["capacity"], 0.0)
    S, runoff = pull(layout, S, ponded)
    return {**gs, "storage": S}, {"sewer_offer": runoff, "record": record}


def pervious_step(layout, pol, gp, gs, f, ext, has_data):
    """`Surface.run` for PerviousSurface."""
    g = {**gp, **derived(PerviousSurface, gp)}
    S = gs["storage"]
    area = g["area"]
    shape = area.shape
    m = f["surface"]["pervious"]
    dry = deposition_vqip(
        pol,
        layout,
        m["nhx-dry"] * area,
        m["noy-dry"] * area,
        m["srp-dry"] * area,
        shape,
    )
    wet = deposition_vqip(
        pol,
        layout,
        m["nhx-wet"] * area,
        m["noy-wet"] * area,
        m["srp-wet"] * area,
        shape,
    )
    S = _where(has_data, push(layout, push(layout, S, dry), wet), S)
    S = simple_deposition(
        layout, pol, S, gp["pollutant_load"], area, gp["static"]["has_load"]
    )

    def pull_fn(S, pools, request):
        S, reply = pull(layout, S, request)
        return S, pools, reply

    S, _, flows = ihacres(
        layout,
        pol,
        S,
        None,
        pull_fn,
        f["precip"],
        g["et0_coefficient"],
        f["et0"],
        f["temp"],
        g,
    )
    S = soil_temperature(pol, S, f["temp"], g)
    record = _record(flows, flows, g["et0_coefficient"] + jnp.zeros(shape))
    return {**gs, "storage": S}, {"route": flows, "record": record}


def growing_pull(layout, pol, nitrate):
    """`GrowingSurface.pull_storage` as pull_fn(S, pools, request)."""

    def pull_fn(S, pools, request):
        vol = S[..., 0]
        nonzero = vol != 0
        reply = vq.v_change(layout, S, jnp.minimum(request, vol))
        if nitrate:
            prop = _div(reply[..., 0], vol)
            din, got_i = pool_extract(
                pools[..., DIN, :], pools[..., DIN, :] * prop[..., None]
            )
            don, got_o = pool_extract(
                pools[..., DON, :], pools[..., DON, :] * prop[..., None]
            )
            pools2 = pools.at[..., DIN, :].set(din).at[..., DON, :].set(don)
            nitrate_s = pol.get(S, "nitrate")
            ammonia_s = pol.get(S, "ammonia")
            nitrite_s = pol.get(S, "nitrite")
            dissolved_n = nitrate_s + ammonia_s + nitrite_s
            reply = pol.set(
                reply, "nitrate", _div(got_i[..., N] * nitrate_s, dissolved_n)
            )
            reply = pol.set(
                reply, "ammonia", _div(got_i[..., N] * ammonia_s, dissolved_n)
            )
            reply = pol.set(
                reply, "nitrite", _div(got_i[..., N] * nitrite_s, dissolved_n)
            )
            reply = pol.set(reply, "phosphate", got_i[..., P])
            reply = pol.set(reply, "org-phosphorus", got_o[..., P])
            reply = pol.set(reply, "org-nitrogen", got_o[..., N])
            pools = _where(nonzero, pools2, pools)
        S2 = vq.extract(layout, S, reply)
        return _where(nonzero, S2, S), pools, _where(nonzero, reply, 0.0)

    return pull_fn


def adjust_to_liquid(pol, v, dep_n, dep_p, in_n, in_p):
    """`GrowingSurface.adjust_vqip_to_liquid` (nitrate modelled)."""
    fn = _div(in_n, dep_n)
    fp = _div(in_p, dep_p)
    has_n, has_p = dep_n > 0, dep_p > 0
    for name in ("nitrate", "ammonia", "org-nitrogen"):
        v = pol.set(v, name, jnp.where(has_n, pol.get(v, name) * fn, pol.get(v, name)))
    for name in ("phosphate", "org-phosphorus"):
        v = pol.set(v, name, jnp.where(has_p, pol.get(v, name) * fp, pol.get(v, name)))
    return v


def growing_step(
    layout, pol, nitrate, nr_iter, key, klass, gp, gs, f, ext, has_data, doy, leap
):
    """`Surface.run` for GrowingSurface and GardenSurface."""
    g = {**gp, **derived(klass, gp)}
    pool_p = {**gp["pool"], **derived_pool(gp["pool"])}
    S = gs["storage"]
    pools = gs["pools"]
    area = g["area"]
    shape = area.shape
    m = f["surface"][key]
    precip, et0, temp = f["precip"], f["et0"], f["temp"]
    pull_fn = growing_pull(layout, pol, nitrate)

    # --- calc_crop_cover ---------------------------------------------------
    raw_doy = doy
    doy_adj = jnp.where(leap & (doy > 59), doy - 1, doy)
    das = gs["days_after_sow"]
    none = das < 0
    harvested = ~none & (raw_doy == g["harvest_day"])
    new_das = jnp.where(
        none,
        jnp.where(raw_doy == g["sowing_day"], 0.0, -1.0),
        jnp.where(harvested, -1.0, das + 1),
    )
    crop_cover = jnp.where(harvested, 0.0, gs["crop_cover"])
    ground_cover = jnp.where(harvested, 0.0, gs["ground_cover"])
    crop_factor = quick_interp(
        doy_adj,
        g["crop_factor_stage_dates"],
        g["crop_factor_stages"],
        g["crop_factor_stage_dates_n"],
    )
    growing = new_das > 0
    five = jnp.full(shape, 5)
    crop_cover = jnp.where(
        growing,
        quick_interp(doy_adj, g["harvest_sow_calendar"], g["crop_cover_stages"], five),
        crop_cover,
    )
    ground_cover = jnp.where(
        growing,
        quick_interp(
            doy_adj, g["harvest_sow_calendar"], g["ground_cover_stages"], five
        ),
        ground_cover,
    )
    root_zone_depletion = jnp.maximum(g["field_capacity_m"] - S[..., 0] / area, 0.0)
    stress = jnp.where(
        root_zone_depletion < g["readily_available_water"],
        1.0,
        jnp.maximum(
            0.0,
            _div(
                g["total_available_water"] - root_zone_depletion,
                (1 - g["ET_depletion_factor"]) * g["total_available_water"],
            ),
        ),
    )
    et0_coefficient = stress * crop_factor

    # --- atmospheric_deposition (dry, via the nutrient pool) ----------------
    nhx, noy, srp = m["nhx-dry"] * area, m["noy-dry"] * area, m["srp-dry"] * area
    dep_n = noy + nhx
    dep_p = srp
    pools_d = pools.at[..., FAST, N].add(dep_n * pool_p["fraction_dry_n_to_fast"])
    pools_d = pools_d.at[..., DIN, N].add(
        dep_n * pool_p["fraction_dry_n_to_dissolved_inorganic"]
    )
    pools_d = pools_d.at[..., ADS, P].add(dep_p)
    in_n = dep_n * pool_p["fraction_dry_n_to_dissolved_inorganic"]
    v = deposition_vqip(pol, layout, nhx, noy, srp, shape)
    v = adjust_to_liquid(pol, v, dep_n, dep_p, in_n, 0.0)
    S_d = push(layout, S, v)
    # --- precipitation_deposition (wet: all to dissolved inorganic) ---------
    nhx, noy, srp = m["nhx-wet"] * area, m["noy-wet"] * area, m["srp-wet"] * area
    dep_n = noy + nhx
    dep_p = srp
    pools_d = pools_d.at[..., DIN, N].add(dep_n).at[..., DIN, P].add(dep_p)
    v = deposition_vqip(pol, layout, nhx, noy, srp, shape)
    v = adjust_to_liquid(pol, v, dep_n, dep_p, dep_n, dep_p)
    S_d = push(layout, S_d, v)
    S = _where(has_data, S_d, S)
    pools = _where(has_data, pools_d, pools)

    # --- simple_deposition --------------------------------------------------
    S = simple_deposition(
        layout, pol, S, gp["pollutant_load"], area, gp["static"]["has_load"]
    )

    # --- ihacres --------------------------------------------------------------
    S, pools, flows = ihacres(
        layout, pol, S, pools, pull_fn, precip, et0_coefficient, et0, temp, g
    )
    ie, ssf, perc = (
        flows["infiltration_excess"],
        flows["subsurface_flow"],
        flows["percolation"],
    )

    if nitrate:
        # --- effective_precipitation_flushing --------------------------------
        out_n = (
            pol.get(ssf, "ammonia")
            + pol.get(ssf, "nitrite")
            + pol.get(ssf, "nitrate")
            + pol.get(perc, "ammonia")
            + pol.get(perc, "nitrite")
            + pol.get(perc, "nitrate")
            + pol.get(ie, "ammonia")
            + pol.get(ie, "nitrite")
            + pol.get(ie, "nitrate")
        )
        out_p = (
            pol.get(ssf, "phosphate")
            + pol.get(perc, "phosphate")
            + pol.get(ie, "phosphate")
        )
        din, _ = pool_extract(pools[..., DIN, :], jnp.stack([out_n, out_p], -1))
        pools = pools.at[..., DIN, :].set(din)
        out_n = (
            pol.get(ssf, "org-nitrogen")
            + pol.get(perc, "org-nitrogen")
            + pol.get(ie, "org-nitrogen")
        )
        out_p = (
            pol.get(ssf, "org-phosphorus")
            + pol.get(perc, "org-phosphorus")
            + pol.get(ie, "org-phosphorus")
        )
        don, _ = pool_extract(pools[..., DON, :], jnp.stack([out_n, out_p], -1))
        pools = pools.at[..., DON, :].set(don)

        # --- fertiliser ------------------------------------------------------
        nhx, noy, srp = (
            m["nhx-fertiliser"] * area,
            m["noy-fertiliser"] * area,
            m["srp-fertiliser"] * area,
        )
        dep_n, dep_p = noy + nhx, srp
        pools = pools.at[..., DIN, N].add(dep_n).at[..., DIN, P].add(dep_p)
        v = deposition_vqip(pol, layout, nhx, noy, srp, shape)
        v = adjust_to_liquid(pol, v, dep_n, dep_p, dep_n, dep_p)
        S = push(layout, S, v)

        # --- manure ----------------------------------------------------------
        nhx, noy, srp = (
            m["nhx-manure"] * area,
            m["noy-manure"] * area,
            m["srp-manure"] * area,
        )
        dep_n, dep_p = noy + nhx, srp
        to_di = pool_p["fraction_manure_to_dissolved_inorganic"]
        to_fast = pool_p["fraction_manure_to_fast"]
        in_n, in_p = dep_n * to_di["N"], dep_p * to_di["P"]
        pools = pools.at[..., DIN, N].add(in_n).at[..., DIN, P].add(in_p)
        pools = pools.at[..., FAST, N].add(dep_n * to_fast["N"])
        pools = pools.at[..., FAST, P].add(dep_p * to_fast["P"])
        v = deposition_vqip(pol, layout, nhx, noy, srp, shape)
        v = adjust_to_liquid(pol, v, dep_n, dep_p, in_n, in_p)
        S = push(layout, S, v)

    # --- calculate_soil_temperature -------------------------------------------
    S = soil_temperature(pol, S, temp, g)

    if nitrate:
        S, pools, ie, ssf, perc = nutrient_processes(
            layout,
            pol,
            nr_iter,
            g,
            pool_p,
            S,
            pools,
            ie,
            ssf,
            perc,
            new_das,
            precip,
            raw_doy,
            crop_cover,
            ground_cover,
        )

    new_state = {
        **gs,
        "storage": S,
        "pools": pools,
        "days_after_sow": new_das,
        "crop_cover": crop_cover,
        "ground_cover": ground_cover,
    }
    if key == "garden":
        new_state["evaporation"] = flows["evaporation"]
        new_state["precipitation"] = flows["precipitation"]
    route = {"infiltration_excess": ie, "subsurface_flow": ssf, "percolation": perc}
    record = _record(route, flows, et0_coefficient)
    return new_state, {"route": route, "record": record}


def nutrient_processes(
    layout,
    pol,
    nr_iter,
    g,
    pool_p,
    S,
    pools,
    ie,
    ssf,
    perc,
    das,
    precip,
    raw_doy,
    crop_cover,
    ground_cover,
):
    """GrowingSurface processes after soil temperature, in WSIMOD's order."""
    area = g["area"]
    shape = area.shape

    # --- calc_temperature_dependence_factor ---------------------------------
    T = pol.get(S, "temperature")
    tdf = jnp.where(T > 5, jnp.power(2.0, (T - 20) / 10), jnp.where(T > 0, T / 5, 0.0))

    # --- calc_soil_moisture_dependence_factor -------------------------------
    smc = S[..., 0] / area
    wet = smc >= g["field_capacity_m"]
    dry = smc <= g["wilting_point_m"]
    mid = ~wet & ~dry
    fc_comp = _pow(
        (g["field_capacity_m"] - smc) / (g["thetaupp"] * g["rooting_depth"]),
        g["thetapow"],
        mid,
    )
    fc_comp = (1 - g["satact"]) * fc_comp + g["satact"]
    wp_comp = _pow(
        (smc - g["wilting_point_m"]) / (g["thetalow"] * g["rooting_depth"]),
        g["thetapow"],
        mid,
    )
    smdf = jnp.where(
        wet,
        g["satact"],
        jnp.where(dry, 0.0, jnp.minimum(jnp.minimum(1.0, wp_comp), fc_comp)),
    )

    # --- soil_pool_transformation -------------------------------------------
    nitrate_s, ammonia_s = pol.get(S, "nitrate"), pol.get(S, "ammonia")
    nitrate_proportion = _div(nitrate_s, nitrate_s + ammonia_s)

    def process(pools, par, src, dst):
        request = jnp.stack(
            [
                par["N"] * tdf * smdf * pools[..., src, N],
                par["P"] * tdf * smdf * pools[..., src, P],
            ],
            -1,
        )
        new_src, got = pool_extract(pools[..., src, :], request)
        pools = pools.at[..., src, :].set(new_src)
        pools = pools.at[..., dst, :].add(got)
        return pools, got

    pools, _ = process(pools, pool_p["degrhpar"], HUMUS, FAST)
    pools, a = process(pools, pool_p["dishpar"], HUMUS, DON)
    inc_do = 0 + a
    pools, a = process(pools, pool_p["minfpar"], FAST, DIN)
    inc_di = 0 + a
    pools, a = process(pools, pool_p["disfpar"], FAST, DON)
    inc_do = inc_do + a
    pools, a = process(pools, pool_p["immobdpar"], DIN, FAST)
    inc_di = inc_di - a

    zero = jnp.zeros(shape + (layout.size,))
    in_, out_ = zero, zero
    up = inc_di[..., N] > 0
    in_ = pol.set(
        in_, "nitrate", jnp.where(up, inc_di[..., N] * nitrate_proportion, 0.0)
    )
    in_ = pol.set(
        in_, "ammonia", jnp.where(up, inc_di[..., N] * (1 - nitrate_proportion), 0.0)
    )
    out_ = pol.set(
        out_, "nitrate", jnp.where(up, 0.0, -inc_di[..., N] * nitrate_proportion)
    )
    out_ = pol.set(
        out_, "ammonia", jnp.where(up, 0.0, -inc_di[..., N] * (1 - nitrate_proportion))
    )
    for name, amount in (
        ("org-nitrogen", inc_do[..., N]),
        ("phosphate", inc_di[..., P]),
        ("org-phosphorus", inc_do[..., P]),
    ):
        up = amount > 0
        in_ = pol.set(in_, name, jnp.where(up, amount, 0.0))
        out_ = pol.set(out_, name, jnp.where(up, 0.0, -amount))
    S = push(layout, S, in_)
    S, _ = pull_pollutants(layout, S, out_)

    # --- calc_crop_uptake -----------------------------------------------------
    growing = das > 0
    autumn = g["autumn_sow"]
    T = pol.get(S, "temperature")
    temp_func = jnp.where(autumn, jnp.maximum(0.0, jnp.minimum(1.0, (T - 5) / 20)), 1.0)
    d = jnp.where(autumn, das - 25, das)
    uptake_par = (g["uptake1"] - g["uptake2"]) * jnp.exp(-g["uptake3"] * d)
    positive = uptake_par + g["uptake2"] > 0
    n_up = jnp.where(
        positive,
        _div(
            g["uptake1"] * g["uptake2"] * g["uptake3"] * uptake_par,
            jnp.power(g["uptake2"] + uptake_par, 2),
        ),
        0.0,
    )
    n_up = n_up * (temp_func * C.G_M2_TO_KG_M2 * area)
    p_up = n_up * g["uptake_PNratio"]
    vol = S[..., 0]
    avail = _div(jnp.maximum(0.0, vol - g["wilting_point_m"] * area), vol)
    n_max = avail * pools[..., DIN, N]
    p_max = avail * pools[..., DIN, P]
    request = jnp.stack([jnp.minimum(n_up, n_max), jnp.minimum(p_up, p_max)], -1)
    din, got = pool_extract(pools[..., DIN, :], request)
    pools_u = pools.at[..., DIN, :].set(din)
    out_ = pol.set(pol.set(zero, "nitrate", got[..., N]), "phosphate", got[..., P])
    S_u, _ = pull_pollutants(layout, S, out_)
    S = _where(growing, S_u, S)
    pools = _where(growing, pools_u, pools)

    # --- erosion --------------------------------------------------------------
    S, pools, ie, ssf, perc = erosion(
        layout,
        pol,
        g,
        S,
        pools,
        ie,
        ssf,
        perc,
        precip,
        raw_doy,
        crop_cover,
        ground_cover,
    )

    # --- denitrification ------------------------------------------------------
    smc = S[..., 0] / area
    fc = g["field_capacity_m"]
    ratio = smc / fc
    saturated = smc > fc
    partial = ~saturated & (ratio > g["limpar"])
    dependence = jnp.where(
        saturated,
        1.0,
        _pow((ratio - g["limpar"]) / (1 - g["limpar"]), g["exppar"], partial),
    )
    din_n = pools[..., DIN, N]
    din_conc = _div(din_n, S[..., 0]) * C.KG_M3_TO_MG_L
    half_sat = _div(din_conc, din_conc + g["hsatINs"])
    denitrified = din_n * half_sat * dependence * tdf * g["denpar"]
    din, got = pool_extract(
        pools[..., DIN, :], jnp.stack([denitrified, jnp.zeros(shape)], -1)
    )
    pools_dn = pools.at[..., DIN, :].set(din)
    S_dn, _ = pull_pollutants(layout, S, pol.set(zero, "nitrate", got[..., N]))
    active = saturated | partial
    S = _where(active, S_dn, S)
    pools = _where(active, pools_dn, pools)

    # --- adsorption -------------------------------------------------------------
    S, pools = adsorption(layout, pol, nr_iter, g, S, pools)
    return S, pools, ie, ssf, perc


def erosion(
    layout, pol, g, S, pools, ie, ssf, perc, precip, raw_doy, crop_cover, ground_cover
):
    """`GrowingSurface.erosion` -> (S, pools, ie, ssf, perc)."""
    area = g["area"]
    shape = area.shape
    precipitation_depth = precip * C.M_TO_MM
    rainy = precipitation_depth > 5
    log_arg = (
        precipitation_depth
        * (0.257 + jnp.sin(2 * C.PI * ((raw_doy - 70) / 365)) * 0.09)
        * 2
    )
    rainfall_energy = 8.95 + 8.44 * jnp.log10(jnp.where(rainy, log_arg, 1.0))
    rainfall_energy = rainfall_energy * precipitation_depth
    mobilised_rain = jnp.where(
        rainy, rainfall_energy * (1 - crop_cover) * g["erodibility"], 0.0
    )
    ie_vol = ie[..., 0]
    overland = ie_vol > 0
    mobilised_flow = _pow(ie_vol / area * C.M_TO_MM * 365, g["sreroexp"], overland)
    mobilised_flow = mobilised_flow * (
        (1 - ground_cover)
        * (1 / (0.5 * g["cohesion"]))
        * jnp.sin(g["slope"] / 100)
        / 365
    )
    mobilised_flow = jnp.where(overland, mobilised_flow, 0.0)
    total_flows = ie_vol + ssf[..., 0] + perc[..., 0]
    eroding_flow = total_flows / area * C.M_TO_MM
    transport = jnp.minimum(1.0, _pow(eroding_flow / 4, 1.3, eroding_flow > 0))
    eroded_sed = 1000 * (mobilised_flow + mobilised_rain) * transport
    enrichment = jnp.where(eroding_flow > 4, 1.5, 4 - (4 - 1.5) * eroding_flow / 4)
    active = eroding_flow > 0

    erodable_p = (pools[..., ADS, P] + pools[..., HUMUS, P]) / area * C.KG_M2_TO_KG_KM2
    eroded_p = (
        eroded_sed
        * (
            erodable_p
            / (g["rooting_depth"] * C.M_TO_KM * g["bulk_density"] * C.KG_M3_TO_KG_KM3)
        )
        * enrichment
    )
    eroded_p = eroded_p * (area * C.M2_TO_KM2)
    eroded_sed = eroded_sed * (area * C.M2_TO_KM2)

    def share(filt, vol, amount):
        return _div(filt * vol, total_flows) * amount

    surface_p = share(g["srfilt"], ie_vol, eroded_p)
    surface_sed = share(g["srfilt"], ie_vol, eroded_sed)
    subsurface_p = share(g["macrofilt"], ssf[..., 0], eroded_p)
    subsurface_sed = share(g["macrofilt"], ssf[..., 0], eroded_sed)
    percolation_p = share(g["macrofilt"], perc[..., 0], eroded_p)
    percolation_sed = share(g["macrofilt"], perc[..., 0], eroded_sed)

    eff_p = percolation_p + surface_p + subsurface_p
    has_p = active & (eff_p > 0)
    # NutrientPool.erode_P
    ads_p, humus_p = pools[..., ADS, P], pools[..., HUMUS, P]
    fraction_adsorbed = _div(ads_p, ads_p + humus_p)
    zeros = jnp.zeros(shape)
    ads, got_ads = pool_extract(
        pools[..., ADS, :], jnp.stack([zeros, eff_p * fraction_adsorbed], -1)
    )
    humus, got_humus = pool_extract(
        pools[..., HUMUS, :], jnp.stack([zeros, eff_p * (1 - fraction_adsorbed)], -1)
    )
    org_removed, inorg_removed = got_humus[..., P], got_ads[..., P]
    pools_e = pools.at[..., ADS, :].set(ads).at[..., HUMUS, :].set(humus)

    def add_p(flow, part):
        f = pol.add(flow, "org-phosphorus", _div(part * org_removed, eff_p))
        return pol.add(f, "phosphate", _div(part * inorg_removed, eff_p))

    ie_e = _where(has_p, add_p(ie, surface_p), ie)
    ssf_e = _where(has_p, add_p(ssf, subsurface_p), ssf)
    perc_e = _where(has_p, add_p(perc, percolation_p), perc)
    pools_e = _where(has_p, pools_e, pools)
    ie_e = pol.add(ie_e, "solids", surface_sed)
    ssf_e = pol.add(ssf_e, "solids", subsurface_sed)
    perc_e = pol.add(perc_e, "solids", percolation_sed)

    return (
        S,
        _where(active, pools_e, pools),
        _where(active, ie_e, ie),
        _where(active, ssf_e, ssf),
        _where(active, perc_e, perc),
    )


def adsorption(layout, pol, nr_iter, g, S, pools):
    """`GrowingSurface.adsorption` -> (S, pools)."""
    area = g["area"]
    shape = area.shape
    bd, rd, kfr, nfr = g["bulk_density"], g["rooting_depth"], g["kfr"], g["nfr"]
    limit = g["adosorption_nr_limit"]
    ad_de_p_pool = pools[..., ADS, P] + pools[..., DIN, P]
    ad_de_p_pool = ad_de_p_pool / (area * C.M2_TO_KM2)
    any_p = ad_de_p_pool != 0
    smc = S[..., 0] / area * C.M_TO_MM
    conc_sol = pools[..., ADS, P] * C.KG_TO_MG / (bd * rd * area)
    coeff = kfr * bd * rd
    shortcut = conc_sol <= 0

    # Shortcut when there is no adsorbed P.
    xn_1_short = _div(ad_de_p_pool, smc + coeff)
    equi_short = kfr * xn_1_short

    # Newton-Raphson, WSIMOD's loop with its break and clamp.
    safe_conc = jnp.where(shortcut, 1.0, conc_sol)
    x0 = jnp.exp((jnp.log(safe_conc) - jnp.log(kfr)) / nfr)
    fxn = x0 * smc + coeff * jnp.power(x0, nfr) - ad_de_p_pool
    xn, xn_1 = x0, x0
    j = jnp.zeros(shape)
    done = jnp.zeros(shape, dtype=bool)
    maxiter = g["adsorption_nr_maxiter"]
    for _ in range(nr_iter):
        go = ~done & (jnp.abs(fxn) > limit) & (j < maxiter)
        fxn_new = xn * smc + coeff * jnp.power(xn, nfr) - ad_de_p_pool
        fprim = smc + nfr * coeff * jnp.power(xn, nfr - 1)
        dx = fxn_new / fprim
        brk = jnp.abs(dx) < 1e-06 * xn
        step = go & ~brk
        cand = xn - dx
        cand = jnp.where(cand <= 0, 1e-10, cand)
        fxn = jnp.where(go, fxn_new, fxn)
        xn_1 = jnp.where(step, cand, xn_1)
        xn = jnp.where(step, cand, xn)
        j = jnp.where(step, j + 1, j)
        done = done | ~go | brk
    equi_nr = kfr * jnp.power(xn_1, nfr)
    equi = jnp.where(shortcut, equi_short, equi_nr)

    change = any_p & (jnp.abs(equi - conc_sol) > 1e-06)
    adsdes = (equi - conc_sol) * (1 - jnp.exp(-g["kadsdes"]))
    request_p = adsdes * bd * rd * (area * C.M2_TO_KM2)
    adsorb = request_p > 0
    zeros = jnp.zeros(shape)
    zero_v = jnp.zeros(shape + (layout.size,))

    # Adsorb: dissolved inorganic -> adsorbed, pulled from the tank.
    din, adsorbed = pool_extract(pools[..., DIN, :], jnp.stack([zeros, request_p], -1))
    pools_a = pools.at[..., DIN, :].set(din).at[..., ADS, :].add(adsorbed)
    S_a, _ = pull_pollutants(layout, S, pol.set(zero_v, "phosphate", adsorbed[..., P]))
    # Desorb: adsorbed -> dissolved inorganic, pushed into the tank.
    ads, desorbed = pool_extract(pools[..., ADS, :], jnp.stack([zeros, -request_p], -1))
    pools_d = pools.at[..., ADS, :].set(ads).at[..., DIN, :].add(desorbed)
    S_d = push(layout, S, pol.set(zero_v, "phosphate", desorbed[..., P]))

    S_new = _where(adsorb, S_a, S_d)
    pools_new = _where(adsorb, pools_a, pools_d)
    return _where(change, S_new, S), _where(change, pools_new, pools)


def garden_irrigation_demand(index: LandIndex, gp, gs):
    """`GardenSurface.calculate_irrigation_demand` -> (n,) volumes."""
    g = {**gp, **derived(GardenSurface, gp)}
    return garden_demand_from(
        index.float_accuracy,
        gs["storage"],
        gs["evaporation"],
        gs["precipitation"],
        g["capacity"],
        g["area"],
    )


def garden_demand_from(
    float_accuracy, storage, evaporation, precipitation, capacity, area
):
    """`GardenSurface.calculate_irrigation_demand` from the garden's values."""
    demand = jnp.maximum(evaporation[..., 0] - precipitation[..., 0], 0.0)
    vol = storage[..., 0]
    cmd = tk.changed_volume(vol, jnp.maximum(capacity - vol, 0.0)) / area
    return jnp.where(cmd <= float_accuracy, 0.0, demand)


# ----------------------------------------------------------------------------
# Land.run
# ----------------------------------------------------------------------------


def land_run(idx: LandIndex, order, surface_land, params, state, f, ext):
    """One `Land.run` for every Land -> (state, outputs), given the replies
    to its pushes (`ext`)."""
    mid, offers = land_offers(idx, order, surface_land, params, state, f)
    return land_apply_replies(idx, mid, offers, ext), offers


def land_offers(idx: LandIndex, order, surface_land, params, state, f):
    """`Land.run` up to its pushes -> (state, offers).

    Python pushes three times: each ImperviousSurface's runoff to sewers
    (its last function), then percolation, then runoff. Each reply only
    goes back into the store it came from, so the offers can all be made
    first and the replies applied afterwards (`land_apply_replies`).
    """
    layout = idx.layout
    pol = Pol(layout)
    new_state = dict(state)
    outputs = {}
    routes = {}
    for g_id, (key, klass) in enumerate(GROUPS):
        gp, gs = params[key], state[key]
        lands_of = surface_land[g_id]
        ff = {
            "precip": f["land"]["precipitation"][lands_of],
            "et0": f["land"]["et0"][lands_of],
            "temp": f["land"]["temperature"][lands_of],
            "surface": f["surface"],
        }
        has_data = f["has_data"][key]
        if key == "impervious":
            gs2, out = impervious_step(layout, pol, gp, gs, ff, None, has_data)
        elif key == "pervious":
            gs2, out = pervious_step(layout, pol, gp, gs, ff, None, has_data)
        else:
            gs2, out = growing_step(
                layout,
                pol,
                idx.nitrate,
                idx.max_nr_iter,
                key,
                klass,
                gp,
                gs,
                ff,
                None,
                has_data,
                f["doy"],
                f["leap"],
            )
        new_state[key] = gs2
        outputs[key] = out
        routes[g_id] = out.get("route")

    # Route to Land's tanks in surface order (PerviousSurface.route).
    tanks = state["land"]["tanks"]
    size = layout.size
    stacked = {}
    for name in ("infiltration_excess", "subsurface_flow", "percolation"):
        parts = [
            (
                routes[g][name]
                if routes[g] is not None
                else jnp.zeros((len(surface_land[g]), size))
            )
            for g in range(len(GROUPS))
        ]
        stacked[name] = parts
    for k in range(order.shape[1]):
        g_ids, i_ids = order[:, k, 0], order[:, k, 1]
        routed = (g_ids >= 0) & jnp.isin(g_ids, jnp.asarray(_ROUTED))
        for tank, name in (
            (SR, "infiltration_excess"),
            (SS, "subsurface_flow"),
            (PC, "percolation"),
        ):
            contribution = _gather(stacked[name], g_ids, i_ids, size)
            pushed = push(layout, tanks[:, tank], contribution)
            tanks = tanks.at[:, tank].set(_where(routed, pushed, tanks[:, tank]))

    # Land.run after the surfaces: what it offers.
    rt = params["land"]["residence_time"]
    pc, percolation = pull_outflow(layout, tanks[:, PC], rt[:, PC])
    sr, surface_runoff = pull_outflow(layout, tanks[:, SR], rt[:, SR])
    ss, subsurface_runoff = pull_outflow(layout, tanks[:, SS], rt[:, SS])
    total = vq.sum_(layout, surface_runoff, subsurface_runoff)
    new_state["land"] = {"tanks": jnp.stack([sr, ss, pc], axis=1)}
    outputs["land"] = {
        "percolation_offer": percolation,
        "runoff_offer": total,
        "runoff_offered": total[:, 0] > 0,
        "surface_runoff": surface_runoff[:, 0],
        "subsurface_runoff": subsurface_runoff[:, 0],
    }
    return new_state, outputs


def land_apply_replies(idx: LandIndex, state, offers, ext):
    """Put the replies to `land_offers`' pushes back where they came from."""
    layout = idx.layout
    fa = idx.float_accuracy
    imp = state["impervious"]
    state = {
        **state,
        "impervious": {
            **imp,
            "storage": push(layout, imp["storage"], ext["sewer_reply"]),
        },
    }
    sr, ss, pc = (state["land"]["tanks"][:, k] for k in (SR, SS, PC))
    reply = ext["percolation_reply"]
    pc = _where(reply[:, 0] > fa, push(layout, pc, reply), pc)
    land = offers["land"]
    total = land["runoff_offer"]
    reply = ext["runoff_reply"]
    returned = land["runoff_offered"] & (reply[:, 0] > 0)
    reply_surface = vq.v_change(
        layout, reply, _div(reply[:, 0] * land["surface_runoff"], total[:, 0])
    )
    reply_subsurface = vq.v_change(
        layout, reply, _div(reply[:, 0] * land["subsurface_runoff"], total[:, 0])
    )
    sr = _where(
        returned & (reply_surface[:, 0] > 0), push(layout, sr, reply_surface), sr
    )
    ss = _where(
        returned & (reply_subsurface[:, 0] > 0), push(layout, ss, reply_subsurface), ss
    )
    return {**state, "land": {"tanks": jnp.stack([sr, ss, pc], axis=1)}}


_ROUTED = (GROUP_ID["pervious"], GROUP_ID["growing"], GROUP_ID["garden"])


def _gather(parts, g_ids, i_ids, size):
    """parts[g][i] for each (g, i); zeros where g < 0."""
    out = jnp.zeros((g_ids.shape[0], size))
    for g, part in enumerate(parts):
        if part.shape[0] == 0:
            continue
        sel = g_ids == g
        idx = jnp.where(sel, i_ids, 0)
        out = jnp.where(sel[:, None], part[idx], out)
    return out
