# WSIMOD compile: design

Status: **draft v3**. Phase 0 done: JAX confirmed (see
[compile-phase0.md](compile-phase0.md)).

## Goal

Build and explore models in normal WSIMOD, then call

```python
cm = wsimod.compiled.compile(model, pollutants=None)
```

to get a fixed-structure, JAX-backed `CompiledModel` for workloads where the
**model structure is fixed and only parameters change**: calibration, Monte
Carlo, sensitivity analysis and scenario sweeps. Two targets:

1. **Throughput.** Run many parameter sets in one call (`vmap`).
2. **Differentiability.** Gradients of any loss with respect to every float
   parameter (`grad` through `lax.scan`).

The Python model stays the reference implementation. The compiled model must
match it within a tolerance. Any deliberate difference is listed and justified
in [compile-deviations.md](compile-deviations.md).

## Non-goals

- Compiling arbitrary user subclasses, patches (`wsimod.extensions`) or custom
  functions appended to surface `inflows`/`processes`/`outflows`. `compile()`
  is strict and fails with a list of every unsupported component.
- A hybrid that mixes Python and compiled components within a run.
- Bit-for-bit equality with the Python model.

## First-version scope

The first version must compile both reference models as they are, i.e. work
with WSIMOD as it is, not a simplified subset. That fixes the supported
classes (exact types, as found in the loaded models):

| Kind | Classes | small | large |
| --- | --- | --- | --- |
| Surfaces | `ImperviousSurface` | 1 | 111 |
| | `PerviousSurface` | 1 | 0 |
| | `GrowingSurface` (with nutrient pool) | 1 | 2,376 |
| | `GardenSurface` (with nutrient pool; receives Demand garden water) | 1 | 111 |
| Nodes | `Land` (incl. `apply_irrigation`) | 1 | 111 |
| | `Node` (junction) | 2 | 392 |
| | `Sewer` | 1 | 382 |
| | `ResidentialDemand` | 1 | 301 |
| | `Groundwater` | 1 | 81 |
| | `River` (incl. biochemistry when nitrate is present) | 1 | 81 |
| | `WWTW` | 1 | 75 |
| | `Waste` | 1 | 3 |
| | `UnlimitedDistribution` | 0 | 1 |
| | `Reservoir`, `FWTW` | 1 each | 0 |
| Tanks | `Tank`, `ResidenceTank`, `QueueTank` | 9 | 952 |
| Arcs | `Arc` | 15 | 3,280 |

Not needed by either model, so deferred: decay (`DecayTank`/`DecayArc` with
non-empty decays), `Catchment`, `QueueGroundwater`, `RiverReservoir`,
`IrrigationSurface`, `VariableAreaSurface`, `EnfieldFoulSewer`, queue and
decay arcs.

## Backend: JAX

| Need | How JAX provides it |
| --- | --- |
| Monte Carlo over parameter sets | `vmap` over a leading batch axis |
| Gradients | Reverse mode through `lax.scan` over time; `jax.checkpoint` over chunks for long runs |
| Fixed topology | Handler dispatch (`push_set_handler[tag]` etc.) is resolved in Python **while JAX traces**, so it costs nothing at runtime and needs no recursion |
| Branches | `jnp.where` / `lax.cond` |

Numba was considered. It is not differentiable, and running it inside JAX via
`pure_callback` breaks `grad` (unless we hand-write adjoints) and serialises
`vmap`. A forward-only Numba backend remains possible later, if single-run CPU
speed turns out to matter. It is not part of this plan.

## Two compile stages

| Stage | What it does | When it reruns |
| --- | --- | --- |
| `wsimod.compiled.compile(model)` | Python walks the model and builds the static structure plus parameter, state and forcing arrays | When the **structure** changes: topology, component types, orchestration, VQIP layout |
| XLA compile (first call of a jitted function) | Traces and builds machine code | When **shapes or program structure** change: number of timesteps, batch size, recorded outputs. **Never when parameter values change.** |

Consequences:

- **Every float parameter is a runtime input.** There is no list of free
  parameters to fix at compile time.
- **Monte Carlo:** pass the full parameter tree with a batch axis on every
  leaf, broadcasting the leaves you aren't varying. Every sampling design then
  reuses one compiled program. Batches run in fixed-size chunks, so a change
  in N doesn't recompile. On CPU, plain `vmap` uses one core, so batches are
  sharded across host devices with `jax.shard_map`
  (`XLA_FLAGS=--xla_force_host_platform_device_count=N`, set before JAX is
  imported). Phase 0 measured this matching Numba `prange` throughput.
- **Gradients:** one reverse pass gives the gradient for all parameters.
- **Losses are not compiled in.** `simulate` and its VJP are compiled once.
  The loss is applied outside them:
  `out, vjp = jax.vjp(simulate, params)`, then `g_out = grad(loss)(out, obs)`,
  then `g_params = vjp(g_out)`. Changing the loss never recompiles the
  simulation.
- Integer-like settings (queue lengths, timearea keys, crop calendar days) are
  part of the structure, not parameters.

### Keeping XLA compile time bounded on large models

If tracing unrolls every node and arc in Python, the XLA program grows with
the model, and compile time can reach minutes for large models. We counter
this with:

1. **Grouping by type within a phase.** All surfaces of one class, and all
   nodes of one type, run as a single array op. The program then grows with
   the number of *component types*, not components.
2. **Graph colouring.** Two nodes in the same phase that push into the same
   capacity-limited receiver must still run in order (first come, first
   served). At compile time the nodes are coloured so that nodes of the same
   colour share no receivers. Each colour is vectorised, and colours run in
   sequence.
3. **Loops over index arrays for sequential routing.** River discharge order
   and other chains run as `fori_loop`/`scan` over index arrays, so program
   size stays constant.
4. **JAX's persistent compilation cache**, so each model structure compiles
   once across sessions.

Phase 0 measures compile time against model size to check that this works.

## VQIP layout

- `pollutants=None` uses WSIMOD's current `constants.POLLUTANTS` and its
  additive/non-additive split. Otherwise the layout is exactly the list the
  user passes.
- Array layout: `[volume, *additive, *non_additive]`, `float64`, each block
  in the user's order. Implemented in `wsimod/compiled/layout.py`
  (`VQIPLayout`, immutable and hashable so it can be a static jit argument).
- **Same representation as WSIMOD's dicts:** additive pollutants are stored
  as mass totals, non-additive pollutants (temperature, DO, pH) as
  concentrations. WSIMOD blends non-additive concentrations by volume when
  summing, leaves them unchanged when extracting, distilling or changing
  volume, and keeps them at zero volume. (An earlier draft stored them
  volume-weighted. That makes summing linear, but extracting non-linear, and
  loses the concentration of an emptied store, so it couldn't match WSIMOD.)
- The array operations in `wsimod/compiled/vqip.py` reproduce `WSIObj`'s
  `sum_vqip`, `extract_vqip`, `v_change_vqip`, `v_distill_vqip`, `ds_vqip`,
  `concentration_to_total`, `total_to_concentration` and `compare_vqip`
  bit for bit (property-tested), except that XLA flushes subnormal numbers
  to zero (deviation D7).
- Each kernel declares the pollutants it needs. A process whose pollutants
  are all excluded is dropped. A process missing only some of its required
  pollutants is a compile error naming what is missing.
- The pollutant list and constants (`FLOAT_ACCURACY`, etc.) are fixed at
  compile time.

## Conservation by construction

All state changes go through these primitives. No kernel writes to state
directly.

Conserved quantities are volume and additive pollutant masses. Non-additive
pollutants are concentrations and aren't conserved. Implemented in
`wsimod/compiled/primitives.py`.

| Primitive | Effect |
| --- | --- |
| `transfer(state, src, dst, request)` | Moves `min(request, available[src])` as a whole VQIP between two stores. Can't create water or make a store negative. In matrix form, `S += Bᵀ F` where every internal arc's column sums to zero. |
| `boundary_in(dst, flux, tag)` / `boundary_out(src, flux, tag)` | The only places water enters or leaves: precipitation, the Waste outlet, consumption by demand, etc. Tagged and recorded in a `Ledger`. |
| `evaporate(src, volume, tag)` | Removes pure water (`v_distill_vqip`): pollutant masses and concentrations stay. Recorded as an outflow. |
| `transform(store, Δmass, tag)` | Pollutant-only changes (decay, nitrification, uptake), recorded as explicit pollutant sources and sinks. Volume untouched. |

`compile()` checks structurally that every flux goes through these
primitives and every boundary is registered, so the mass balance holds by
construction. The `Ledger` accumulates totals per boundary tag, and
`balance_residual` audits a run exactly: change in storage minus net
boundary and transformation fluxes is zero to rounding (property-tested on
random sequences of primitive calls, with and without smoothing). The Python
per-timestep mass-balance check is not needed in the compiled model.

## Smoothing (opt-in)

`compile(..., smooth=τ)` replaces `min`/`max`/`clip`/thresholds with
softmin/softplus relaxations of width τ. `smooth=0` (the default) is the
exact model. Its gradients are defined almost everywhere but are zero
wherever a capacity binds. Equivalence tests always use `smooth=0`.

## Architecture

```
wsimod/compiled/
  registry.py     # exact type → lowering. Uses class objects, never __name__
                  # (ResidentialDemand renames its class to "Demand").
  layout.py       # VQIP layout; store, arc and boundary indexing; tag → int
  frontend.py     # Model → (static structure, params pytree, state0 pytree, forcing[T, n])
                  # Includes grouping by type and graph colouring.
  writeback.py    # compiled state → Python objects
  vqip.py         # array versions of WSIObj's VQIP operations
  primitives.py   # transfer, boundary_in/out, evaporate, transform, Ledger
  smooth.py       # exact or smoothed min / max / clip
  kernels/
    land.py         # batched over all surfaces of a class
    tanks.py        # Tank, ResidenceTank, QueueTank / QueueArc ring buffers
    distribution.py # water-filling push/pull distribution, arc capacity
    nodes/          # groundwater, river, reservoir, wtw, demand, sewer, waste, ...
  step.py         # traced step(state, forcing_t, params) from orchestration + river order
  runtime.py      # CompiledModel
  losses.py       # nse, kge, log_nse, rmse, pbias as plain jnp functions
```

### `CompiledModel` API (planned)

```python
cm = compile(model, pollutants=None, smooth=0.0, record=None)
params = cm.default_params()                 # pytree of every float parameter
out = cm.simulate(params)                    # one run, Model.run-shaped outputs
outs = cm.run_batch(batched_params, chunk=256)
loss, grads = cm.value_and_grad(loss_fn, obs, params)
cm.write_back(model)                         # push final state into Python objects
```

`record=` chooses which outputs are kept. This matters for memory with large
batches, and changing it retraces.

### Results

- **Naming (phase 2).** Compiling assigns every store, arc and surface a
  stable name-to-index map, so compiled outputs are always labelled with
  WSIMOD names, never raw array positions.
- **Single run (phase 5).** `cm.simulate(params)` returns a results object
  with two views: the raw arrays (for loss functions; differentiable), and
  `.to_wsimod()`, which gives the same `flows`, `tanks` and `surfaces`
  tables as `Model.run`, so existing analysis and plotting code works
  unchanged. `cm.write_back(model)` copies the final state into the Python
  objects, to inspect it or carry on running in Python.
- **Batches (phase 6).** Every output gains a leading run axis. Available as
  a long-format table with a `run` column, plus summary helpers (quantiles,
  ensemble means). An xarray Dataset (run × time × element × variable) is an
  option if the extra dependency is wanted (open question).

## Test model: one catchment

`tests/compiled/fixtures/single_catchment.py` builds a synthetic, seeded
catchment (5 years daily) that closes the water balance with one outlet:

| Arc | From → To | Role |
| --- | --- | --- |
| `land_to_river` | Land → River | surface + subsurface runoff |
| `land_to_gw` | Land → Groundwater | percolation |
| `land_to_sewer` | Land → Sewer | impervious runoff |
| `gw_to_river` | Groundwater → River | baseflow |
| `river_to_reservoir` | River → Reservoir | abstraction (pull only, capacity 3e4 m³/d) |
| `river_to_mixer` | River → Mixer | river discharge |
| `reservoir_to_fwtw` | Reservoir → FWTW | raw water |
| `fwtw_to_dist` | FWTW → Distribution | treated water |
| `fwtw_to_sewer` | FWTW → Sewer | treatment losses |
| `dist_to_demand` | Distribution → Demand | supply |
| `demand_to_sewer` | Demand → Sewer | foul water |
| `demand_to_land` | Demand → Land | garden irrigation |
| `sewer_to_wwtw` | Sewer → WWTW | high preference |
| `sewer_overflow` | Sewer → Mixer | low preference (CSO) |
| `wwtw_to_mixer` | WWTW → Mixer | effluent |
| `mixer_to_outlet` | Mixer → Waste | outlet |

Land has four surfaces: a PerviousSurface (`rural`), an ImperviousSurface
(`urban`), an arable GrowingSurface (`arable`, maize calendar with fertiliser,
manure and an initial soil store) and a GardenSurface (`garden`) irrigated by
the Demand.
Golden outputs from the Python model are in `tests/compiled/golden/`
(regenerate with `python -m tests.compiled.make_golden`), and
`tests/compiled/test_golden.py` checks the Python model still reproduces them.

A second, large reference model is `tests/compiled/model_node_4100.zip`
(1,427 nodes, 3,280 arcs, 2,598 surfaces, 12 pollutants). It is **local only**
(not tracked in git; `tests/compiled/fixtures/large_model.py` loads it and
everything skips if it's absent). Its one-year golden outputs go to
`tests/compiled/golden/local/` (`python -m tests.compiled.make_golden --large`)
and are checked by `pytest tests/compiled --run-large`. See
[compile-phase0.md](compile-phase0.md) for both models' Python baselines.

The small model's pollutants are `phosphate, org-phosphorus, ammonia,
nitrate, nitrite, org-nitrogen, solids, bod` (additive) and `temperature`
(non-additive): a subset of WSIMOD's defaults, so it also exercises a
user-defined VQIP layout. With nitrate present, River biochemistry, the
nutrient pools and the nitrite step all run. The large model uses all 12
default pollutants.

## Phases

0. **Baseline and backend gate.**
   - Build the test catchment, save golden outputs, profile the Python run.
   - JAX benchmark: a batched IHACRES kernel plus `transfer` in a `lax.scan`
     over 10 years. Measure per-step cost, scaling at batch sizes 1, 100 and
     1,000, compile time against model size (1, 10 and 100 copies), and check
     gradients against finite differences.
   - **Gate:** confirm JAX. **Done:** passed, see
     [compile-phase0.md](compile-phase0.md).
1. **Primitives and VQIP layout.** Property tests (hypothesis) against
   `core.py`, including a direct test of conservation. **Done:**
   `wsimod/compiled/{layout,vqip,primitives,smooth}.py`, tested in
   `tests/compiled/test_vqip.py` and `test_primitives.py`.
2. **Frontend, registry and write-back.** Test: compile, then write back
   without running, and check the model state is unchanged.
   **Done:** `registry.py` and `specs.py` classify every attribute of every
   first-version class; `capture.py` captures and restores state and the
   independent parameters (derived values, mirrors and unused inputs
   excluded, checked against `apply_overrides`); `frontend.py` reads the
   structure, schedule, deterministic river order and forcing, and rejects
   unsupported behaviour with one `CompileError`. Tests: write back without
   running changes nothing; capture mid-run, restore into a fresh model and
   continue gives identical results, on both models. Details and findings for
   later phases are in [compile-phase2.md](compile-phase2.md).
3. **Land kernel**: Impervious, Pervious, Growing and Garden surfaces with
   their nutrient pools, plus Land's residence tanks and `apply_irrigation`.
   Compare each surface against the Python version at every timestep, on
   both models. **Done:** `wsimod/compiled/land.py`, tested in
   `tests/compiled/test_land.py`. On both models, every step from Python's
   state reaches Python's state and offers within `rtol = 1e-11`; the small
   model also passes a five-year free run and the garden demand check.
   Details are in [compile-phase3.md](compile-phase3.md).
4. **Distribution, arcs and tanks**: water-filling push/pull distribution,
   arc capacity, `Tank`, `ResidenceTank`, `QueueTank`. Compare against Python
   and log every difference in the deviations file. **Done:**
   `wsimod/compiled/{network,tanks}.py`, tested in
   `tests/compiled/test_tanks.py` and `test_network.py`. Distribution
   replays WSIMOD's rounds exactly rather than water-filling (D1 and D2 not
   taken). Every top-level call of a year of the small model, five steps of
   the large model, and 400 random calls on a network with every receiver
   kind match Python bit for bit under XLA's exact mode (D8). Details are in
   [compile-phase4.md](compile-phase4.md).
5. **All first-version nodes and the time loop** (see the scope table),
   including River biochemistry and Demand garden water to GardenSurface.
   Full equivalence against the small model's golden outputs (tracked) and
   the large model's one-year golden outputs (local only, `--run-large`).
   **Done:** `wsimod/compiled/{model,nodes,results}.py` and
   `wsimod.compiled.compile`, tested in `tests/compiled/test_model.py`.
   Every timestep from Python's state matches within 1.5e-12. Free runs
   pass the golden tests: five years of the small model (flows, tanks and
   surfaces) and one year of the large model (flows and every tank). A large-model run takes
   21 ms per step against Python's 918 ms. Details are in
   [compile-phase5.md](compile-phase5.md).
6. **Monte Carlo.** `run_batch`, benchmarked against Python on both models.
7. **Differentiability.** Gradient checks against finite differences (smooth
   and exact). Twin-experiment calibration with optax: generate synthetic
   observations from known parameters, then check calibration recovers them.
8. **Grow the supported set** beyond the two reference models: decay, the
   deferred classes listed under the scope. CI runs every example model in
   both modes.

## Risks

- **Semantic drift between two implementations.** Guarded by golden-output
  equivalence tests in CI.
- **XLA compile time on large models.** Guarded by grouping by type, graph
  colouring and loops over index arrays, and measured in phase 0.
- **Per-step overhead of JAX on CPU for single runs.** Measured in phase 0.
  Amortised by batching.
- **Zero gradients where capacities bind.** Addressed by opt-in smoothing.
