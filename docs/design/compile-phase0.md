# WSIMOD compile: phase 0 results

Date: 2026-12-14. Machine: Windows 11, 20 logical CPUs, CPU only.
Environment: the `compiled` pixi environment (`pixi.toml`): Python 3.12,
JAX 0.12.1 (CPU, float64), Numba 0.68.1, NumPy 2.5, pandas 3.1.

**Gate decision: JAX confirmed**, with design requirements that come out of
the measurements:

1. **Group components by type, and loop over index arrays for sequential
   routing.** Unrolling per node is not viable: compile time grows
   superlinearly, and the large model has 1,427 nodes and 473 entries in its
   river discharge order.
2. **`run_batch` must shard the batch across CPU host devices.** Plain `vmap`
   uses one core.
3. **The first version must cover the real models.** In the large model,
   2,376 of 2,598 surfaces are GrowingSurfaces, and surface processes are
   half the runtime. Since `compile()` is strict, a Pervious + Impervious
   first version couldn't compile it. **Decided:** the first version
   supports every class in both reference models (see the scope table in
   [compile.md](compile.md)).

## 1. Python baselines: two models

The two models stress different parts of WSIMOD, so both are tracked.

| | small: single-catchment test model | large: `model_node_4100` |
| --- | --- | --- |
| Source | `tests/compiled/fixtures/single_catchment.py` | `tests/compiled/model_node_4100.zip` (local only, not tracked) |
| Nodes / arcs | 11 / 15 | 1,427 / 3,280 |
| Surfaces | 2 (Pervious, Impervious) | 2,598 (2,376 Growing, 111 Garden, 111 Impervious) in 111 Land nodes |
| Other nodes | Groundwater, River, Reservoir, FWTW, Distribution, Demand, Sewer, WWTW, Waste | 392 junction Nodes, 382 Sewers, 301 ResidentialDemands, 81 Groundwater, 81 River, 75 WWTW, 1 UnlimitedDistribution, 3 Waste |
| Pollutants | 5 (no nitrate: river biochemistry off) | 12 (river biochemistry on) |
| Load / build time | <0.1 s | 25 s (`Model.load`, unified parquet data) |
| **ms per timestep, `record_all=True`** | **1.11** | **918** |
| **ms per timestep, `record_all=False`** | **0.66** | **821** |
| Measured over | 1,826 steps (5 years), best of 3 | 365 steps (1 year) |

The large model costs about 0.8–0.9 s per timestep, so one 24-year run
(8,766 steps) takes about 2 hours in Python, and a 1,000-member Monte Carlo
study would take months of CPU time. That is the workload `compile()` targets.

### Where the time goes

Shares of `Model.run` wall time under cProfile with `record_all=True` (small:
whole run; large: 60 steps). The large model's Land split comes from a
separate 20-step profile. The recording row is measured directly, as the
difference between the `record_all=True` and `False` timings.

| | small | large |
| --- | --- | --- |
| Land surfaces (`Surface.run` and all surface processes) | 10.1% (`Land.run` total, not split) | **48.7%** |
| Land network pushes (rest of `Land.run`) | (included above) | ~1% |
| River `distribute` (discharge through junctions downstream) | 5.0% | **17.6%** |
| WWTW `make_discharge` | 2.2% | 11.4% |
| Sewer `make_discharge` | 7.8% | 4.2% |
| Demand `create_demand` | 8.3% | 2.9% |
| FWTW `treat_water` + Reservoir `make_abstractions` | 8.8% | n/a |
| Mass-balance accounting (`node_`/`arc_mass_balance` + `empty_vqip` for the sums) | ~26% | ~12% |
| Recording (`record_all=True` vs `False`; includes the `dir()` scan of every node) | ~41% | ~11% |

- **Small model: dominated by per-timestep overheads.** About half its
  runtime is bookkeeping (mass balance and recording), and the rest is the
  network protocol (push/pull, checks, VQIP dict copies).
- **Large model: dominated by land surfaces and network propagation.**
  Surfaces are about 0.28 ms per surface per timestep, spread over about 15
  GrowingSurface processes at 1–6% each: soil pool transformation 6.4%,
  IHACRES 5.6%, adsorption 3.3%, deposition, manure, fertiliser, crop cover,
  erosion, denitrification, and others. No single hotspot, so porting one
  process at a time wouldn't help much. It needs the whole surface kernel.
  River and WWTW discharges through the junction network take a further
  ~30%.
- Both are dominated by VQIP dict operations: `sum_vqip` alone is 9% (small)
  and 19% (large) of self time, with 11 million calls in 60 steps of the
  large model.

## 2. Backend benchmark

`benchmarks/compiled/phase0_backend_spike.py` and `phase0_multidevice.py`.
The kernel is a representative stand-in, not a WSIMOD port: IHACRES-style
surfaces with VQIP pollutant mixing and distilling, three residence tanks,
groundwater, and a chain of river tanks routed sequentially. Size is C
catchments × 2 surfaces, 10 years daily (3,652 steps). JAX and Numba agree to
about 1e-16 relative to each column's scale. The kernel is much simpler than
either real model, so its timings can't be compared directly with the Python
baselines.

### Single run (per timestep)

| C | stores | JAX compile | JAX µs/step | Numba µs/step |
| --- | --- | --- | --- | --- |
| 1 | 7 | 0.42 s | 0.14 | 0.20 |
| 10 | 70 | 0.26 s | 1.39 | 1.46 |
| 100 | 700 | 0.30 s | 13.2 | 14.7 |

For single runs on CPU, JAX `scan` is as fast as a Numba loop for this kernel.

### Batch throughput (ms per run)

| C | N | JAX `vmap`, 1 device | JAX sharded over 20 host devices | Numba `prange`, 20 threads |
| --- | --- | --- | --- | --- |
| 1 | 1000 | 0.539 | **0.057** | 0.091 |
| 10 | 200 | 6.80 | **0.598** | 0.684 |
| 10 | 1000 | 5.89 | 0.803 | **0.611** |

Plain `vmap` on CPU gives almost no throughput gain: XLA runs it on one core.
Sharding the batch over host devices
(`XLA_FLAGS=--xla_force_host_platform_device_count=N` plus `jax.shard_map`)
uses all cores and matches Numba. **Implication:** `XLA_FLAGS` must be set
before JAX is imported, so `wsimod.compiled` has to handle device setup on
import (or document it clearly).

### Compile time against model size

| C | vectorised over catchments + `fori_loop` routing | unrolled (one traced block per catchment) |
| --- | --- | --- |
| 1 | 0.18 s | 0.18 s |
| 10 | 0.25 s | 1.28 s |
| 100 | 0.31 s | **43.9 s** |

This confirms the design: grouping by type keeps compile time roughly
constant, while per-node unrolling grows superlinearly. At the large model's
size (111 Land nodes, 473 routing entries), unrolling would be unusable.

### Gradients (C=10, 270 parameters)

`value_and_grad` takes 22.7 ms against 5.2 ms for the forward pass alone
(about 4×), and gives gradients for all 270 parameters at once. Compared
against central finite differences:

| Parameter | autodiff | FD | relative error |
| --- | --- | --- | --- |
| `fc[0, 0]` | -9.665668e-07 | -9.665670e-07 | 1.4e-07 |
| `fc[9, 1]` | -7.030220e-07 | -7.030220e-07 | 5.8e-09 |
| `rt_gw[0]` | -1.180619e-06 | -1.180619e-06 | 4.3e-10 |
| `rt_gw[9]` | -8.930994e-07 | -8.930994e-07 | 1.7e-10 |

## 3. Things found along the way

Issues 1, 4, 5, 6 and 7 are pre-existing issues in WSIMOD, unrelated to
compiling. None of them are fixed here. WSIMOD issues are now tracked in
[wsimod-bugs.md](wsimod-bugs.md).

1. **The system mass-balance check in `Model.run` never fires**
   (`wsimod/orchestration/model.py`, lines 1038–1060). This is on
   `origin/main` of ImperialCollegeLondon/wsi and dates from commit
   `b98194d` ("Fix some floating point mass balance errors", 2022-11-01).
   `largest = max(sys_in[v], sys_in[v], sys_in[v])`, and `in_10`, `out_10`
   and `ds_10` are all computed from `sys_in[v]`, so the test
   `in_10 - ds_10 - out_10 > FLOAT_ACCURACY` reduces to
   `-sys_in[v] > FLOAT_ACCURACY` and is never true. The intended code
   presumably uses `sys_in`, `sys_out` and `sys_ds`. Node-level checks are
   unaffected.
2. **`ResidentialDemand.__init__` sets `self.__class__.__name__ = "Demand"`**,
   which renames the class itself, for every instance. The compile registry
   must key on class objects, never names.
3. **The spike's first version could pull more water from a soil store than
   it held**, driving pollutant masses negative. This is exactly what the
   planned `transfer` primitive (`min(request, available)`) prevents. It
   supports building conservation and non-negativity into the primitives
   rather than into each kernel.
4. **`Model.reinit()` fails on a model that hasn't run yet.** Decay tanks
   look up temperature at `t=None` (`KeyError: ('temperature', None)` in
   `DecayObj.make_decay`). The benchmarks rebuild the model per run instead.
5. **`Model.load` with a `unified_data_file` doesn't set `model.dates`** when
   the config has no `dates` key, so `model.run()` without explicit dates
   fails. The benchmark derives dates from the parquet file.
6. **`tests/test_example_files.py` fails when the repo path contains a
   space** (as here: "OneDrive - Imperial College London"). The test passes
   the YAML path to the `wsimod` CLI unquoted. It fails in both the pixi and
   anaconda environments. The other 168 tests pass under pixi.

7. **The river discharge order depends on Python's hash seed.**
   `Model.assign_upstream` (`wsimod/orchestration/model.py:800`) builds each
   upstreamness level from `set(...)`, so rivers at the same level come out
   in a different order in each process. `Model.load` recomputes the order
   and ignores the `river_discharge_order` saved in the config. In the large
   model, 46 of 81 positions differ between `PYTHONHASHSEED=0` and `1`. The
   effect on results is floating-point summation order only: at most 4e-16
   relative in flows over 90 days, well inside the golden-test tolerance
   (rtol 1e-12). **For the compiled version:** the frontend must sort nodes
   deterministically (by upstreamness, then name), so compiled runs are
   reproducible across processes.

## Reproducing

The environment is defined in `pixi.toml` at the repo root:

- `default`: WSIMOD plus test dependencies (pytest, hypothesis, and the demo
  libraries the tutorial tests need).
- `compiled`: `default` plus Numba (conda-forge) and JAX (PyPI, because
  conda-forge has no `jaxlib` build for Windows).

```bash
pixi install -e compiled
pixi run make-golden                         # regenerate golden outputs
pixi run test-compiled                       # golden test
pixi run -e compiled bench-python            # Python models: small + large (~15 min)
pixi run -e compiled bench-spike             # JAX vs Numba kernel
pixi run -e compiled bench-multidevice       # JAX sharded over CPU host devices
```
