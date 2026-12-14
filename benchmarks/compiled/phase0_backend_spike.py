"""Phase 0 backend spike: JAX vs Numba on a representative WSIMOD-like kernel.

The kernel isn't a faithful WSIMOD port. It reproduces the *kind* of work a
compiled WSIMOD timestep does, so the backends can be compared:

- IHACRES-style pervious surfaces (exp, power, min/max, a branch on the sign
  of net recharge), with VQIP arrays [volume, additive..., non_additive...]
  and pollutant mixing / distilling,
- three residence tanks per catchment (surface, subsurface, percolation),
- groundwater residence tank,
- a chain of river tanks routed sequentially (upstream outflow arrives the
  same timestep), ending at an outlet.

Model size is C catchments x S surfaces. Measured:

1. single-run cost per timestep (JAX scan vs Numba loop),
2. batch scaling over parameter sets (JAX vmap vs Numba prange),
3. JAX compile time vs model size for two designs:
   - "vectorised": array ops over catchments + fori_loop for river routing,
   - "unrolled": a Python loop over catchments while tracing (per-node code),
4. gradients vs central finite differences.

Run:
    python benchmarks/compiled/phase0_backend_spike.py
"""

import os
import time

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numba  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

T = 3652  # 10 years, daily
S = 2  # surfaces per catchment
P = 4  # pollutants: 3 additive + 1 non-additive (layout [vol, a, a, a, na])
ADD = np.array([False, True, True, True, False])  # mask over VQIP entries
NA = np.array([False, False, False, False, True])
SEED = 1


# ----------------------------------------------------------------------------
# Inputs and parameters
# ----------------------------------------------------------------------------


def make_forcing(C, seed=SEED):
    rng = np.random.default_rng(seed)
    doy = np.arange(T) % 365
    season = np.sin(2 * np.pi * (doy - 80) / 365)
    wet = rng.random((T, C)) < 0.45
    precip = np.where(wet, rng.gamma(0.8, 5.5, (T, C)), 0.0) * 1e-3
    et0 = np.clip(2.0 + 1.5 * season[:, None] + rng.normal(0, 0.3, (T, C)), 0.1, None)
    temp = 10.5 + 7.5 * season[:, None] + rng.normal(0, 1.5, (T, C))
    return np.stack([precip, et0 * 1e-3, temp], axis=-1)  # [T, C, 3]


def make_params(C):
    rng = np.random.default_rng(SEED + 1)
    return {
        "area": rng.uniform(1e6, 1e7, (C, S)),
        "depth": np.full((C, S), 0.5),
        "fc": rng.uniform(0.25, 0.35, (C, S)),
        "wp": np.full((C, S), 0.12),
        "infcap": np.full((C, S), 0.05),
        "sc": np.full((C, S), 0.05),
        "pc": np.full((C, S), 0.6),
        "ihp": np.full((C, S), 8.0),
        "dep": rng.uniform(1e-9, 1e-8, (C, S, 3)),
        "rt_surf": np.full(C, 1.0),
        "rt_sub": np.full(C, 5.0),
        "rt_perc": np.full(C, 50.0),
        "rt_gw": np.full(C, 60.0),
        "riverrc": np.full(C, 0.6),
    }


def make_state0(prm):
    C = prm["area"].shape[0]
    soil = np.zeros((C, S, 1 + P))
    soil[..., 0] = prm["area"] * prm["depth"] * 0.25
    soil[..., 4] = soil[..., 0] * 10.0  # temperature, volume-weighted
    return {
        "soil": soil,
        "land": np.zeros((C, 3, 1 + P)),  # surface, subsurface, percolation tanks
        "gw": np.zeros((C, 1 + P)),
        "river": np.zeros((C, 1 + P)),
    }


# ----------------------------------------------------------------------------
# JAX: vectorised over catchments, fori_loop routing
# ----------------------------------------------------------------------------


def _jx_vchange(v, new_vol):
    """Scale a VQIP to a new volume at the same concentration."""
    ratio = jnp.where(
        v[..., :1] > 0, new_vol[..., None] / jnp.maximum(v[..., :1], 1e-300), 0.0
    )
    return v * ratio


def _jx_surfaces(soil, f, prm):
    precip = f[:, None, 0]
    et0 = f[:, None, 1]
    temp = f[:, None, 2]
    area, depth = prm["area"], prm["depth"]
    fc_m, wp_m = prm["fc"] * depth, prm["wp"] * depth

    infil = jnp.minimum(precip, prm["infcap"])
    excess = jnp.maximum(precip - infil, 0.0)
    smc = soil[..., 0] / area
    cmd = jnp.maximum(fc_m - smc, 0.0)
    evap = et0 * jnp.minimum(1.0, jnp.exp(2 * (1 - cmd / (depth - wp_m))))
    ratio = jnp.minimum(1.0, (cmd / (depth - fc_m)) ** prm["ihp"])
    outflow = infil * (1 - ratio)
    evap = jnp.minimum(evap, precip + smc)

    surface = outflow * prm["sc"] * area + excess * area
    perc = outflow * (1 - prm["sc"]) * prm["pc"] * area
    sub = outflow * (1 - prm["sc"]) * (1 - prm["pc"]) * area
    recharge = (infil - evap - outflow) * area
    through = recharge + sub + perc

    # Deposition (additive mass)
    soil = soil.at[..., 1:4].add(prm["dep"] * area[..., None])

    # Branch 1: net water through soil -> mix in, then pull sub + perc
    inflow = jnp.zeros_like(soil).at[..., 0].set(through).at[..., 4].set(through * temp)
    mixed = soil + inflow
    # Pull no more than is available (what the transfer primitive guarantees)
    sub = jnp.minimum(sub, mixed[..., 0])
    perc = jnp.minimum(perc, mixed[..., 0] - sub)
    sub_v = _jx_vchange(mixed, sub)
    perc_v = _jx_vchange(mixed, perc)
    soil_wet = mixed - sub_v - perc_v

    # Branch 2: net evaporation -> distill (additive mass stays, NA conc stays)
    new_vol = jnp.maximum(soil[..., 0] + through, 0.0)
    conc_scale = jnp.where(
        soil[..., 0] > 0, new_vol / jnp.maximum(soil[..., 0], 1e-300), 0.0
    )
    soil_dry = soil.at[..., 0].set(new_vol).at[..., 4].multiply(conc_scale)

    wet = (through > 0)[..., None]
    soil = jnp.where(wet, soil_wet, soil_dry)
    sub_v = jnp.where(wet, sub_v, 0.0)
    perc_v = jnp.where(wet, perc_v, 0.0)
    surf_v = jnp.zeros_like(soil).at[..., 0].set(surface).at[..., 4].set(surface * temp)
    return soil, surf_v.sum(1), sub_v.sum(1), perc_v.sum(1)


def _jx_local(state, f, prm):
    """Everything except river routing: surfaces, land tanks, groundwater."""
    soil, surf, sub, perc = _jx_surfaces(state["soil"], f, prm)
    land = state["land"] + jnp.stack([surf, sub, perc], axis=1)
    rts = jnp.stack([prm["rt_surf"], prm["rt_sub"], prm["rt_perc"]], axis=1)
    out = land / rts[..., None]
    land = land - out
    gw = state["gw"] + out[:, 2]
    gw_out = gw / prm["rt_gw"][:, None]
    gw = gw - gw_out
    river_in = out[:, 0] + out[:, 1] + gw_out
    return soil, land, gw, river_in


def jx_step(state, f, prm):
    soil, land, gw, river_in = _jx_local(state, f, prm)

    # Sequential routing down the chain: river c receives river c-1's outflow.
    C = river_in.shape[0]

    def route(c, carry):
        river, upstream = carry
        r = river[c] + river_in[c] + upstream
        q = r * prm["riverrc"][c]
        return river.at[c].set(r - q), q

    river, outlet = lax.fori_loop(0, C, route, (state["river"], jnp.zeros(1 + P)))
    return {"soil": soil, "land": land, "gw": gw, "river": river}, outlet


def jx_simulate(prm, state0, forcing):
    def body(state, f):
        return jx_step(state, f, prm)

    _, outlet = lax.scan(body, state0, forcing)
    return outlet  # [T, 1+P]


# ----------------------------------------------------------------------------
# JAX: unrolled over catchments (one traced block per catchment)
# ----------------------------------------------------------------------------


def jx_simulate_unrolled(prm, state0, forcing):
    """Same model, but traced as one block of code per catchment."""
    C = forcing.shape[1]

    def body(state, f):
        new = {k: [] for k in state}
        upstream = jnp.zeros(1 + P)
        for c in range(C):
            pc = {k: v[c : c + 1] for k, v in prm.items()}
            sc = {k: v[c : c + 1] for k, v in state.items()}
            soil, land, gw, river_in = _jx_local(sc, f[c : c + 1], pc)
            r = sc["river"][0] + river_in[0] + upstream
            q = r * pc["riverrc"][0]
            new["soil"].append(soil[0])
            new["land"].append(land[0])
            new["gw"].append(gw[0])
            new["river"].append(r - q)
            upstream = q
        return {k: jnp.stack(v) for k, v in new.items()}, upstream

    _, outlet = lax.scan(body, state0, forcing)
    return outlet


# ----------------------------------------------------------------------------
# Numba: scalar loops, prange over batch members
# ----------------------------------------------------------------------------


@numba.njit(cache=True, fastmath=False)
def nb_run_one(
    forcing,
    area,
    depth,
    fc,
    wp,
    infcap,
    sc,
    pc,
    ihp,
    dep,
    rt_surf,
    rt_sub,
    rt_perc,
    rt_gw,
    riverrc,
    soil,
    land,
    gw,
    river,
    outlet,
):
    Tn, C = forcing.shape[0], forcing.shape[1]
    V = 1 + P
    for t in range(Tn):
        up = np.zeros(V)
        for c in range(C):
            precip, et0, temp = forcing[t, c, 0], forcing[t, c, 1], forcing[t, c, 2]
            surf_tot = np.zeros(V)
            for s in range(S):
                a, d = area[c, s], depth[c, s]
                fc_m, wp_m = fc[c, s] * d, wp[c, s] * d
                infil = min(precip, infcap[c, s])
                excess = max(precip - infil, 0.0)
                smc = soil[c, s, 0] / a
                cmd = max(fc_m - smc, 0.0)
                evap = et0 * min(1.0, np.exp(2 * (1 - cmd / (d - wp_m))))
                outflow = infil * (1 - min(1.0, (cmd / (d - fc_m)) ** ihp[c, s]))
                evap = min(evap, precip + smc)
                surface = outflow * sc[c, s] * a + excess * a
                perc = outflow * (1 - sc[c, s]) * pc[c, s] * a
                sub = outflow * (1 - sc[c, s]) * (1 - pc[c, s]) * a
                through = (infil - evap - outflow) * a + sub + perc
                for k in range(3):
                    soil[c, s, 1 + k] += dep[c, s, k] * a
                if through > 0:
                    soil[c, s, 0] += through
                    soil[c, s, 4] += through * temp
                    vol = soil[c, s, 0]
                    sub = min(sub, vol)
                    perc = min(perc, vol - sub)
                    fs = sub / vol if vol > 0 else 0.0
                    fp = perc / vol if vol > 0 else 0.0
                    for k in range(V):
                        x = soil[c, s, k]
                        land[c, 1, k] += x * fs
                        land[c, 2, k] += x * fp
                        soil[c, s, k] = x - x * fs - x * fp
                else:
                    old = soil[c, s, 0]
                    new = max(old + through, 0.0)
                    soil[c, s, 0] = new
                    soil[c, s, 4] *= new / old if old > 0 else 0.0
                surf_tot[0] += surface
                surf_tot[4] += surface * temp
            for k in range(V):
                land[c, 0, k] += surf_tot[k]
            rin = np.zeros(V)
            for k in range(V):
                o0 = land[c, 0, k] / rt_surf[c]
                o1 = land[c, 1, k] / rt_sub[c]
                o2 = land[c, 2, k] / rt_perc[c]
                land[c, 0, k] -= o0
                land[c, 1, k] -= o1
                land[c, 2, k] -= o2
                gw[c, k] += o2
                g = gw[c, k] / rt_gw[c]
                gw[c, k] -= g
                rin[k] = o0 + o1 + g
            for k in range(V):
                r = river[c, k] + rin[k] + up[k]
                q = r * riverrc[c]
                river[c, k] = r - q
                up[k] = q
        for k in range(V):
            outlet[t, k] = up[k]
    return outlet


PARAM_ORDER = [
    "area",
    "depth",
    "fc",
    "wp",
    "infcap",
    "sc",
    "pc",
    "ihp",
    "dep",
    "rt_surf",
    "rt_sub",
    "rt_perc",
    "rt_gw",
    "riverrc",
]


@numba.njit(parallel=True, cache=True)
def nb_run_batch(
    forcing,
    area,
    depth,
    fc,
    wp,
    infcap,
    sc,
    pc,
    ihp,
    dep,
    rt_surf,
    rt_sub,
    rt_perc,
    rt_gw,
    riverrc,
    soil,
    land,
    gw,
    river,
):
    N = fc.shape[0]
    out = np.zeros((N, forcing.shape[0], 1 + P))
    for n in numba.prange(N):
        nb_run_one(
            forcing,
            area[n],
            depth[n],
            fc[n],
            wp[n],
            infcap[n],
            sc[n],
            pc[n],
            ihp[n],
            dep[n],
            rt_surf[n],
            rt_sub[n],
            rt_perc[n],
            rt_gw[n],
            riverrc[n],
            soil[n].copy(),
            land[n].copy(),
            gw[n].copy(),
            river[n].copy(),
            out[n],
        )
    return out


def nb_simulate(prm, st, forcing):
    st = {k: v.copy() for k, v in st.items()}
    out = np.zeros((forcing.shape[0], 1 + P))
    return nb_run_one(
        forcing,
        *[prm[k] for k in PARAM_ORDER],
        st["soil"],
        st["land"],
        st["gw"],
        st["river"],
        out,
    )


def batched(tree, N, rng=None, vary=("fc", "rt_gw")):
    rng = rng or np.random.default_rng(3)
    out = {}
    for k, v in tree.items():
        b = np.broadcast_to(v, (N,) + v.shape).copy()
        if k in vary:
            b = b * rng.uniform(0.9, 1.1, b.shape)
        out[k] = b
    return out


# ----------------------------------------------------------------------------
# Benchmarks
# ----------------------------------------------------------------------------


def timeit(fn, repeat=3):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        r = fn()
        jax.block_until_ready(r)
        best = min(best, time.perf_counter() - t0)
    return best


def first_call(fn):
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    return time.perf_counter() - t0


def bench_single(sizes):
    print("\n== 1. Single run, 10 years daily (per-timestep cost) ==")
    print(
        f"{'C':>5} {'stores':>7} {'jax compile s':>14} {'jax us/step':>12} "
        f"{'numba us/step':>14} {'max col diff':>13}"
    )
    for C in sizes:
        prm, f = make_params(C), make_forcing(C)
        st = make_state0(prm)
        jf = jax.jit(jx_simulate)
        comp = first_call(lambda: jf(prm, st, f))
        tj = timeit(lambda: jf(prm, st, f))
        nb_simulate(prm, st, f)  # compile
        tn = timeit(lambda: nb_simulate(prm, st, f))
        a, b = np.asarray(jf(prm, st, f)), nb_simulate(prm, st, f)
        rel = np.max(np.abs(a - b).max(0) / np.maximum(np.abs(b).max(0), 1e-300))
        assert b.min() >= -1e-6 * np.abs(b).max(), "negative outlet VQIP entry"
        n_stores = C * (S + 3 + 2)
        print(
            f"{C:>5} {n_stores:>7} {comp:>14.2f} {tj / T * 1e6:>12.2f} "
            f"{tn / T * 1e6:>14.2f} {rel:>13.1e}"
        )


def bench_batch(C, Ns):
    print(f"\n== 2. Batch scaling, C={C}, 10 years ==")
    print(
        f"{'N':>6} {'jax s':>8} {'jax ms/run':>11} {'numba s':>8} {'numba ms/run':>13}"
    )
    prm, f = make_params(C), make_forcing(C)
    st = make_state0(prm)
    jb = jax.jit(jax.vmap(jx_simulate, in_axes=(0, 0, None)))
    for N in Ns:
        bp, bs = batched(prm, N), batched(st, N, vary=())
        first_call(lambda: jb(bp, bs, f))
        tj = timeit(lambda: jb(bp, bs, f), repeat=2)
        args = [bp[k] for k in PARAM_ORDER] + [
            bs["soil"],
            bs["land"],
            bs["gw"],
            bs["river"],
        ]
        nb_run_batch(f, *args)
        tn = timeit(lambda: nb_run_batch(f, *args), repeat=2)
        print(
            f"{N:>6} {tj:>8.2f} {tj / N * 1e3:>11.2f} {tn:>8.2f} {tn / N * 1e3:>13.2f}"
        )
    print(f"(numba threads: {numba.get_num_threads()})")


def bench_compile(sizes):
    print("\n== 3. JAX compile time vs model size ==")
    print(f"{'C':>5} {'vectorised s':>13} {'unrolled s':>11}")
    for C in sizes:
        prm, f = make_params(C), make_forcing(C)
        st = make_state0(prm)
        jax.clear_caches()
        tv = first_call(lambda: jax.jit(jx_simulate)(prm, st, f))
        jax.clear_caches()
        tu = first_call(lambda: jax.jit(jx_simulate_unrolled)(prm, st, f))
        print(f"{C:>5} {tv:>13.2f} {tu:>11.2f}")


def bench_grad(C=10):
    print(f"\n== 4. Gradients vs finite differences, C={C} ==")
    prm, f = make_params(C), make_forcing(C)
    st = make_state0(prm)
    obs = np.asarray(jax.jit(jx_simulate)(prm, st, f))[:, 0]

    def loss(p):
        q = jx_simulate(p, st, f)[:, 0]
        return jnp.mean((q - obs) ** 2) / jnp.mean(obs**2)

    p0 = {k: jnp.asarray(v) for k, v in prm.items()}
    p0["fc"] = p0["fc"] * 1.05
    p0["rt_gw"] = p0["rt_gw"] * 0.9
    vg = jax.jit(jax.value_and_grad(loss))
    comp = first_call(lambda: vg(p0))
    tg = timeit(lambda: vg(p0))
    tf = timeit(lambda: jax.jit(loss)(p0))
    _, g = vg(p0)
    lf = jax.jit(loss)
    print(
        f"value_and_grad: compile {comp:.2f}s, run {tg * 1e3:.1f} ms "
        f"(forward only {tf * 1e3:.1f} ms) "
        f"for {sum(v.size for v in p0.values())} params"
    )
    for name, idx in [
        ("fc", (0, 0)),
        ("fc", (C - 1, 1)),
        ("rt_gw", (0,)),
        ("rt_gw", (C - 1,)),
    ]:
        x = float(p0[name][idx])
        h = 1e-6 * abs(x)
        up = dict(p0, **{name: p0[name].at[idx].set(x + h)})
        dn = dict(p0, **{name: p0[name].at[idx].set(x - h)})
        fd = (float(lf(up)) - float(lf(dn))) / (2 * h)
        ad = float(g[name][idx])
        print(
            f"  d/d{name}{list(idx)}: autodiff {ad: .6e}  FD {fd: .6e}  "
            f"rel err {abs(ad - fd) / max(abs(fd), 1e-30):.1e}"
        )


if __name__ == "__main__":
    print(
        f"jax {jax.__version__} ({jax.devices()[0].platform}), "
        f"numba {numba.__version__}, "
        f"x64={jax.config.jax_enable_x64}"
    )
    bench_single([1, 10, 100])
    bench_batch(1, [1, 100, 1000])
    bench_batch(10, [1, 100])
    bench_compile([1, 10, 100])
    bench_grad()
