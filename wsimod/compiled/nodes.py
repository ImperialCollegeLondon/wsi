"""Node kernels: WSIMOD's orchestration functions over a batch of nodes.

Each kernel does the same operations, in the same order, as the Python
method it replaces, for a batch of nodes of one class (`Batch`), using the
distribution kernels of network.py for the node's pushes and pulls. Masked
members read and write spare rows.

State that only a node's own functions use lives here (WTW liquor, FWTW
previous_pulled and solids, River lags); receiver state is network.py's.
Trackers that `end_timestep` resets (Demand totals, `bio_in`, ...) are not
kept: nothing reads them within a timestep.

See docs/design/compile-phase5.md.
"""

from dataclasses import dataclass
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

from wsimod.core import constants as C

from . import network as nw
from . import tanks as tk
from . import vqip as vq
from .tanks import changed_volume as cv


@dataclass
class Batch:
    """The members of one level: `nodes` (W,) global indices, `mask` (W,),
    and each call's CallSite rows (`sites`, by call name)."""

    nodes: jnp.ndarray
    mask: jnp.ndarray
    sites: Dict[str, nw.CallSite]


@dataclass
class Ctx:
    """What kernels need besides params and state."""

    net: nw.NetIndex
    routes: Dict[str, nw.Routes]  # by call name
    forcing: Dict  # this timestep's node forcing: {(group, var): (n+1,)}
    local: Dict[str, np.ndarray]  # group -> row of each node (-1: none)
    size: Dict[str, int]  # group -> rows (the spare row is `size`)


def rows(ctx, group, b: Batch):
    """Row of each member in `group`; the spare row where masked out."""
    local = jnp.asarray(ctx.local[group])
    idx = local[jnp.clip(b.nodes, 0, local.shape[0] - 1)]
    return jnp.where(b.mask & (idx >= 0), idx, ctx.size[group])


def _push(ctx, P, S, b, call, x, active=None):
    active = b.mask if active is None else b.mask & active
    net_state, reply = nw.push_distributed(
        ctx.net, P["net"], S["net"], b.sites[call], x, active, ctx.routes[call]
    )
    return {**S, "net": net_state}, reply


def _pull(ctx, P, S, b, call, request, active=None):
    active = b.mask if active is None else b.mask & active
    net_state, reply = nw.pull_distributed(
        ctx.net, P["net"], S["net"], b.sites[call], request, active, ctx.routes[call]
    )
    return {**S, "net": net_state}, reply


def _set(S, path, r, value):
    """S with S[path][r] = value (path a tuple of keys)."""
    head, *rest = path
    if not rest:
        return {**S, head: S[head].at[r].set(value)}
    return {**S, head: _set(S[head], tuple(rest), r, value)}


def _get(S, path):
    for k in path:
        S = S[k]
    return S


# ----------------------------------------------------------------------------
# WTW
# ----------------------------------------------------------------------------


def treat_current_input(L, wp, influent, liquor, treated):
    """`WTW.treat_current_input` -> (liquor, solids, treated).

    `wp`: this batch's WTW params (rows). Returns the new liquor, the solids
    (volume and additive entries; non-additive entries are WSIMOD's
    never-written zeros, so callers pass their own where they matter) and
    the new treated.
    """
    na, ad = _idx(L, L.na), _idx(L, L.add)
    lm = wp["liquor_multiplier"]  # (B, L): volume and additive entries
    lm_vol = lm[:, 0]
    discharge = jnp.zeros_like(influent)
    new_liquor = liquor
    if len(na):
        lv, iv = liquor[:, 0], influent[:, 0]
        den = lv + iv * lm_vol
        ok = den != 0  # WSIMOD would divide by zero (wsimod-bugs.md #16)
        safe = jnp.where(ok, den, 1.0)
        num = (
            liquor[:, na] * lv[:, None]
            + influent[:, na] * iv[:, None] * lm_vol[:, None]
        )
        discharge = discharge.at[:, na].set(influent[:, na])
        new_liquor = new_liquor.at[:, na].set(
            # Python raises here; keep the old value instead.
            jnp.where(ok[:, None], num / safe[:, None], liquor[:, na])
        )
    # Additive pollutants, then volume (WSIMOD's loop order; each entry is
    # independent, so the order does not change any value).
    temp = influent[:, L.index("temperature")] if "temperature" in L.names else None
    constant = wp["constant"]
    vol_constant = 1 - wp["percent_solids"] - lm_vol  # WTW.calculate_volume
    constant = constant.at[:, 0].set(vol_constant)
    if len(ad):
        tf = jnp.power(
            wp["exponent"][:, ad], C.DECAY_REFERENCE_TEMPERATURE - temp[:, None]
        )
        discharge = discharge.at[:, ad].set(influent[:, ad] * constant[:, ad] * tf)
    discharge = discharge.at[:, 0].set(influent[:, 0] * constant[:, 0] * 1)
    new_liquor = new_liquor.at[:, 0].set(influent[:, 0] * lm[:, 0])
    new_liquor = new_liquor.at[:, ad].set(influent[:, ad] * lm[:, ad])
    solids = jnp.zeros_like(influent)
    solids = solids.at[:, 0].set(influent[:, 0] * wp["percent_solids"])
    solids = solids.at[:, ad].set(
        influent[:, ad] - discharge[:, ad] - new_liquor[:, ad]
    )
    return new_liquor, solids, vq.sum_(L, treated, discharge)


def _wtw_params(P, group, r):
    wp = jax.tree_util.tree_map(lambda x: x[r], P[group])
    if group == "wwtw":  # the receiver's parameter (network.py)
        wp["throughput"] = P["net"]["wwtw"]["throughput"][r]
    return wp


def wwtw_calculate_discharge(ctx, P, S, b):
    L = ctx.net.layout
    fa = ctx.net.float_accuracy
    r = rows(ctx, "wwtw", b)
    w = {k: v[r] for k, v in S["net"]["wwtw"].items()}
    wp = _wtw_params(P, "wwtw", r)
    current, storm = w["current_input"], w["stormwater"]
    excess = jnp.maximum(wp["throughput"] - current[:, 0], 0.0)
    avail = storm[:, 0]
    clear = (avail > fa) & (excess > fa)
    to_pull = cv(avail, jnp.minimum(excess, avail))
    storm2, cleared = tk.pull_storage(L, storm, to_pull)
    current = tk._where(clear, vq.sum_(L, current, cleared), current)
    storm = tk._where(clear, storm2, storm)
    liquor = S["wtw"]["wwtw"]["liquor"][r]
    current = vq.sum_(L, current, liquor)
    liquor, _, treated = treat_current_input(L, wp, current, liquor, w["treated"])
    S = _set(S, ("net", "wwtw", "current_input"), r, current)
    S = _set(S, ("net", "wwtw", "stormwater"), r, storm)
    S = _set(S, ("net", "wwtw", "treated"), r, treated)
    return _set(S, ("wtw", "wwtw", "liquor"), r, liquor)


def wwtw_make_discharge(ctx, P, S, b):
    L = ctx.net.layout
    fa = ctx.net.float_accuracy
    r = rows(ctx, "wwtw", b)
    treated = S["net"]["wwtw"]["treated"][r]
    S, reply = _push(ctx, P, S, b, "discharge", treated)
    S = _set(S, ("net", "wwtw", "treated"), r, jnp.zeros_like(treated))
    storm = S["net"]["wwtw"]["stormwater"][r]
    storm = tk._where(reply[:, 0] > fa, vq.sum_(L, storm, reply), storm)
    return _set(S, ("net", "wwtw", "stormwater"), r, storm)


def fwtw_treat_water(ctx, P, S, b):
    L = ctx.net.layout
    r = rows(ctx, "fwtw", b)
    wp = _wtw_params(P, "fwtw", r)
    service = S["net"]["fwtw"]["service"][r]
    cap = wp["service_capacity"]
    target = tk.get_excess(L, service, cap)[:, 0]
    target = jnp.minimum(target, wp["throughput"])
    S, throughput = _pull(ctx, P, S, b, "supply", target)
    deficit = jnp.maximum(target - throughput[:, 0], 0.0)
    own = S["wtw"]["fwtw"]
    deficit = vq.v_change(L, own["previous_pulled"][r], deficit)
    current = vq.sum_(L, throughput, deficit)
    # treated is reset by end_timestep, so it starts each step empty.
    liquor, solids, treated = treat_current_input(
        L, wp, current, own["liquor"][r], jnp.zeros_like(current)
    )
    # FWTW never resets solids (wsimod-bugs.md #14): its non-additive
    # entries keep their old values.
    old_solids = own["solids"][r]
    keep = np.zeros(L.size, dtype=bool)
    keep[list(_idx(L, L.na))] = True
    solids = jnp.where(keep, old_solids, solids)
    push_back = vq.sum_(L, liquor, solids)
    S, _ = _push(ctx, P, S, b, "sludge", push_back)
    service = S["net"]["fwtw"]["service"][r]
    service, excess = tk.push_storage(L, service, cap, treated)
    service = vq.sum_(L, service, excess)  # push_storage(excess, force=True)
    S = _set(S, ("net", "fwtw", "service"), r, service)
    S = _set(S, ("wtw", "fwtw", "liquor"), r, liquor)
    return _set(S, ("wtw", "fwtw", "solids"), r, solids)


# ----------------------------------------------------------------------------
# Demand
# ----------------------------------------------------------------------------


def demand_create_demand(ctx, P, S, b):
    """`ResidentialDemand.create_demand` (with get_demand)."""
    L = ctx.net.layout
    r = rows(ctx, "demand", b)
    dp = jax.tree_util.tree_map(lambda x: x[r], P["demand"])
    # Garden: what the gardens would take, times the efficiency.
    conn = nw.get_connected(
        ctx.net,
        ctx.routes["garden"],
        P["net"],
        S["net"],
        b.sites["garden"],
        b.mask,
    )
    garden = jnp.zeros((r.shape[0], L.size))
    garden = garden.at[:, 0].set(conn["avail"] * dp["gardening_efficiency"])
    # House: consumption, per-person loads, and the temperature blend.
    house = dp["pollutant_load"]
    ad = list(_idx(L, L.add))
    house = house.at[:, ad].set(house[:, ad] * dp["population"][:, None])
    house = house.at[:, 0].set(dp["population"] * dp["per_capita"])
    if "temperature" in L.names:
        w = dp["constant_weighting"]
        temp = ctx.forcing[("demand", "temperature")][r] * (1 - w) + (
            dp["constant_temp"] * w
        )
        house = house.at[:, L.index("temperature")].set(temp)
    total = 0 + garden[:, 0] + house[:, 0]
    S, _ = _pull(ctx, P, S, b, "supply", total)
    S, _ = _push(ctx, P, S, b, "garden", garden)
    S, _ = _push(ctx, P, S, b, "house", house)
    return S


# ----------------------------------------------------------------------------
# Groundwater, Reservoir
# ----------------------------------------------------------------------------


def _storage(S, r):
    return S["net"]["storage"]["storage"][r]


def groundwater_infiltrate(ctx, P, S, b):
    L = ctx.net.layout
    r = rows(ctx, "storage", b)
    gp = jax.tree_util.tree_map(lambda x: x[r], P["groundwater"])
    cap = P["net"]["storage"]["capacity"][r]
    St = _storage(S, r)
    avail = jnp.maximum(St[:, 0] - cap * gp["infiltration_threshold"], 0.0)
    avail = jnp.power(avail * gp["infiltration_pct"], 0.5)
    St, to_send = tk.pull_storage(L, St, avail)
    S = _set(S, ("net", "storage", "storage"), r, St)
    S, retained = _push(ctx, P, S, b, "infiltrate", to_send)
    St = vq.sum_(L, _storage(S, r), retained)
    return _set(S, ("net", "storage", "storage"), r, St)


def groundwater_distribute(ctx, P, S, b):
    L = ctx.net.layout
    r = rows(ctx, "storage", b)
    rt = P["groundwater"]["residence_time"][r]
    St = _storage(S, r)
    St, to_send = tk.pull_storage(L, St, St[:, 0] / rt)
    S = _set(S, ("net", "storage", "storage"), r, St)
    S, retained = _push(ctx, P, S, b, "distribute", to_send)
    St = vq.sum_(L, _storage(S, r), retained)
    return _set(S, ("net", "storage", "storage"), r, St)


def reservoir_make_abstractions(ctx, P, S, b):
    L = ctx.net.layout
    r = rows(ctx, "storage", b)
    cap = P["net"]["storage"]["capacity"][r]
    excess = tk.get_excess(L, _storage(S, r), cap)[:, 0]
    S, reply = _pull(ctx, P, S, b, "supply", excess)
    St, spill = tk.push_storage(L, _storage(S, r), cap, reply)
    St = vq.sum_(L, St, spill)
    return _set(S, ("net", "storage", "storage"), r, St)


# ----------------------------------------------------------------------------
# Sewer
# ----------------------------------------------------------------------------


def _sewer(S, r):
    return {k: v[r] for k, v in S["net"]["sewer"].items()}


def _set_sewer(S, r, qt):
    sewer = {k: S["net"]["sewer"][k].at[r].set(qt[k]) for k in qt}
    return {**S, "net": {**S["net"], "sewer": sewer}}


def sewer_make_discharge(ctx, P, S, b):
    """`Sewer.make_discharge`. The ponded push to Land finds no arc (the
    frontend rejects Sewer -> Land arcs), so ponded water goes straight back
    into the tank, as WSIMOD's would."""
    L = ctx.net.layout
    fa = ctx.net.float_accuracy
    r = rows(ctx, "sewer", b)
    p = P["net"]["sewer"]
    qt = tk.queue_update(L, _sewer(S, r))
    S = _set_sewer(S, r, qt)
    active = qt["active"]
    S, remaining = _push(ctx, P, S, b, "discharge", active)
    sent = vq.extract(L, active, remaining)
    qt, _ = tk.queue_pull_storage_exact(L, _sewer(S, r), sent)
    # Ponded water is taken out; only more than FLOAT_ACCURACY goes back.
    qt, ponded = tk.queue_pull_ponded(L, qt, p["capacity"][r])
    back, _ = tk.queue_push_storage(
        L,
        qt,
        p["capacity"][r],
        ponded,
        jnp.zeros(r.shape, dtype=int),
        fa,
        p["arc_capacity"][r],
        force=True,
    )
    ponds = ponded[:, 0] > fa
    qt = jax.tree_util.tree_map(lambda a, c: tk._where(ponds, a, c), back, qt)
    return _set_sewer(S, r, qt)


# ----------------------------------------------------------------------------
# River
# ----------------------------------------------------------------------------


def _append(buf, count, x, on):
    """Python's `if len(l) > max: del l[0]` then `l.append(x)`, on a
    left-aligned buffer of size max + 1."""
    n = buf.shape[-1]
    full = count >= n
    shifted = jnp.where(full[:, None], jnp.roll(buf, -1, axis=-1), buf)
    pos = jnp.where(full, n - 1, count)
    new = jnp.where(jnp.arange(n) == pos[:, None], x[:, None], shifted)
    return (
        jnp.where(on[:, None], new, buf),
        jnp.where(on, jnp.minimum(count + 1, n), count),
    )


def _sum_last(buf, count, k):
    """`sum(l[-k:])`, left to right as Python's sum (starting from 0)."""
    acc = jnp.zeros(buf.shape[:-1])
    for j in range(k):
        i = count - k + j
        acc = jnp.where(
            i >= 0,
            acc + jnp.take_along_axis(buf, jnp.maximum(i, 0)[:, None], -1)[:, 0],
            acc,
        )
    return acc


def _sum_all(buf, count):
    """`sum(l)`, left to right."""

    def body(j, acc):
        return jnp.where(j < count, acc + buf[:, j], acc)

    return jax.lax.fori_loop(0, buf.shape[-1], body, jnp.zeros(buf.shape[:-1]))


def river_calculate_discharge(ctx, P, S, b):
    """`River.calculate_discharge` -> `biochemical_processes` (only built
    when nitrate is a pollutant)."""
    L = ctx.net.layout
    fa = ctx.net.float_accuracy
    pol = _Pol(L)
    r = rows(ctx, "river", b)
    rp = jax.tree_util.tree_map(lambda x: x[r], P["river"])
    own = jax.tree_util.tree_map(lambda x: x[r], S["river"])
    St = S["net"]["river"]["storage"][r]
    area = P["net"]["river"]["length"][r] * rp["width"]
    vol = St[:, 0]
    depth = vol / area  # update_depth
    w = rp["T_wdays"]
    T = (1 - 1 / w) * pol.get(St, "temperature") + 1 / w * ctx.forcing[
        ("river", "temperature")
    ][r]
    St = pol.set(St, "temperature", T)
    on = b.mask
    lag_t, n_t = _append(own["lag_t"], own["n_t"], T, on)
    tp = pol.get(St, "phosphate") + pol.get(St, "org-phosphorus")
    lag_p, n_p = _append(own["lag_p"], own["n_p"], tp, on)

    run = (vol >= fa) & (T > 0)
    tempfcn = jnp.power(2.0, (T - 20) / 10)
    tempfcn = jnp.where(T < 5, tempfcn * (T / 5), tempfcn)
    din = pol.get(St, "ammonia") + pol.get(St, "nitrate")
    safe_vol = jnp.where(vol != 0, vol, 1.0)
    din_conc = din / safe_vol
    den = din_conc + rp["halfsatINwater"]
    confcn = din_conc / jnp.where(den != 0, den, 1.0)
    denitri = rp["denpar_w"] * area * tempfcn * confcn
    river_denit = jnp.minimum(denitri, 0.5 * din)
    din_ = din - river_denit
    pos = din > 0
    safe_din = jnp.where(pos, din, 1.0)
    for name in ("ammonia", "nitrate"):
        loss = (din - din_) / safe_din * pol.get(St, name)
        St = pol.set(
            St, name, jnp.where(pos, pol.get(St, name) - loss, pol.get(St, name))
        )

    din = pol.get(St, "ammonia") + pol.get(St, "nitrate")
    temp_10 = _sum_last(lag_t, n_t, 10) / 10
    temp_20 = _sum_last(lag_t, n_t, 20) / 20
    tp365 = _sum_all(lag_p, n_p) / rp["max_phosphorus_lag"]
    tempfcn = T / 20 * (temp_10 - temp_20) / 5
    d = tp365 - rp["limpppar"] + rp["hsatTP"]
    totalphosfcn = jnp.where(
        d > 0, (tp365 - rp["limpppar"]) / jnp.where(d > 0, d, 1.0), 0.0
    )
    minprodN = rp["prodNpar"] * totalphosfcn * tempfcn * area * depth
    minprodP = (
        rp["prodPpar"] * totalphosfcn * tempfcn * area * depth * rp["uptake_PNratio"]
    )
    grow = minprodN > 0
    phos, orgp, orgn = (
        pol.get(St, n) for n in ("phosphate", "org-phosphorus", "org-nitrogen")
    )
    nN = jnp.where(
        grow, jnp.minimum(0.5 * din, minprodN), jnp.minimum(0.5 * orgn, -minprodN)
    )
    nP = jnp.where(
        grow, jnp.minimum(0.5 * phos, minprodP), jnp.minimum(0.5 * orgp, -minprodP)
    )
    St = pol.set(St, "phosphate", jnp.where(grow, phos - nP, phos + nP))
    St = pol.set(St, "org-phosphorus", jnp.where(grow, orgp + nP, orgp - nP))
    pos = din > 0
    safe_din = jnp.where(pos, din, 1.0)
    for name in ("ammonia", "nitrate"):
        v = pol.get(St, name)
        change = nN * v / safe_din
        St = pol.set(
            St, name, jnp.where(pos, jnp.where(grow, v - change, v + change), v)
        )
    St = pol.set(St, "org-nitrogen", jnp.where(grow, orgn + nN, orgn - nN))

    din = pol.get(St, "ammonia") + pol.get(St, "nitrate")
    tempfcn1 = jnp.power(jnp.maximum(0.0, T) / 20, 0.3)
    tempfcn2 = (T - temp_20) / 5
    tempfcn = jnp.maximum(0.0, tempfcn1 * tempfcn2)
    macro_N = jnp.minimum(0.5 * din, rp["muptNpar"] * tempfcn * area)
    pos = din > 0
    safe_din = jnp.where(pos, din, 1.0)
    for name in ("ammonia", "nitrate"):
        v = pol.get(St, name)
        St = pol.set(St, name, jnp.where(pos, v - macro_N * v / safe_din, v))
    macro_P = rp["muptPpar"] * tempfcn * jnp.maximum(0.0, totalphosfcn) * area
    phos = pol.get(St, "phosphate")
    St = pol.set(St, "phosphate", phos - jnp.minimum(0.5 * phos, macro_P))

    # Before the early returns, only the temperature and the lags change.
    early = pol.set(S["net"]["river"]["storage"][r], "temperature", T)
    St = tk._where(run, St, early)
    S = _set(S, ("net", "river", "storage"), r, St)
    S = _set(S, ("river", "lag_t"), r, lag_t)
    S = _set(S, ("river", "n_t"), r, n_t)
    S = _set(S, ("river", "lag_p"), r, lag_p)
    S = _set(S, ("river", "n_p"), r, n_p)
    return _set(S, ("river", "depth"), r, jnp.where(on, depth, own["depth"]))


def river_distribute(ctx, P, S, b):
    L = ctx.net.layout
    r = rows(ctx, "river", b)
    St = S["net"]["river"]["storage"][r]
    rc = nw._riverrc(P["net"]["river"], r)
    St, outflow = tk.pull_storage(L, St, St[:, 0] * rc)
    S = _set(S, ("net", "river", "storage"), r, St)
    S, reply = _push(ctx, P, S, b, "discharge", outflow)
    St = vq.sum_(L, S["net"]["river"]["storage"][r], reply)
    return _set(S, ("net", "river", "storage"), r, St)


class _Pol:
    """Named pollutant access (absent names read 0, writes dropped)."""

    def __init__(self, layout):
        self.i = {n: layout.index(n) for n in layout.names}

    def get(self, S, name):
        i = self.i.get(name)
        return S[..., i] if i is not None else jnp.zeros(S.shape[:-1])

    def set(self, S, name, value):
        i = self.i.get(name)
        return S.at[..., i].set(value) if i is not None else S


KERNELS = {
    ("FWTW", "treat_water"): fwtw_treat_water,
    ("Demand", "create_demand"): demand_create_demand,
    ("Groundwater", "infiltrate"): groundwater_infiltrate,
    ("Groundwater", "distribute"): groundwater_distribute,
    ("Sewer", "make_discharge"): sewer_make_discharge,
    ("WWTW", "calculate_discharge"): wwtw_calculate_discharge,
    ("WWTW", "make_discharge"): wwtw_make_discharge,
    ("River", "calculate_discharge"): river_calculate_discharge,
    ("River", "distribute"): river_distribute,
    ("Reservoir", "make_abstractions"): reservoir_make_abstractions,
}

# The distribution calls each function makes: name -> (direction, of_type, tag).
CALLS = {
    ("FWTW", "treat_water"): {
        "supply": ("pull", None, "default"),
        "sludge": ("push", "Sewer", "default"),
    },
    ("Demand", "create_demand"): {
        "garden": ("push", "Land", ("Demand", "Garden")),
        "supply": ("pull", None, "default"),
        "house": ("push", "Sewer", "Demand"),
    },
    ("Land", "run"): {
        "sewer": ("push", ["Sewer"], "default"),
        "percolation": ("push", ["Groundwater"], "default"),
        "runoff": ("push", ["River", "Node"], "default"),
    },
    ("Groundwater", "infiltrate"): {"infiltrate": ("push", "Sewer", "default")},
    ("Groundwater", "distribute"): {
        "distribute": ("push", ["Node", "River", "Waste"], "default")
    },
    ("Sewer", "make_discharge"): {"discharge": ("push", None, "default")},
    ("WWTW", "calculate_discharge"): {},
    ("WWTW", "make_discharge"): {"discharge": ("push", None, "default")},
    ("River", "calculate_discharge"): {},
    ("River", "distribute"): {
        "discharge": ("push", ["River", "Node", "Waste"], "default")
    },
    ("Reservoir", "make_abstractions"): {"supply": ("pull", None, "default")},
    ("Land", "apply_irrigation"): {},
}


def _idx(layout, sl):
    """Indices of a layout slice (`layout.add`, `layout.na`)."""
    return list(range(layout.size))[sl]
