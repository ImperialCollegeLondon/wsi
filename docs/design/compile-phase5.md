# WSIMOD compile: phase 5, nodes and the time loop

Phase 5 joins the Land kernel (phase 3) and distribution (phase 4) into a
whole compiled model:

- every orchestration step of the first-version nodes;
- River discharge;
- `end_timestep`;
- a `lax.scan` over time.

The gate is equivalence with the golden outputs of both reference models.

## What WSIMOD does each timestep

`Model.run`, per date:

1. Set `t` and `monthyear` on every node.
2. Run the orchestration. Both models use the same one:

   | Step | Small | Large | Distribution calls (caller → of_type, tag) |
   | --- | --- | --- | --- |
   | FWTW.treat_water | 1 | 0 | pull default; push liquor + solids → `"Sewer"` |
   | Demand.create_demand | 1 | 301 | get_connected push → `"Land"`, `("Demand", "Garden")`; pull default; push garden → `"Land"`, `("Demand", "Garden")`; push house → `"Sewer"`, `"Demand"` |
   | Land.run | 1 | 111 | impervious runoff → `["Sewer"]`; percolation → `["Groundwater"]`; runoff → `["River", "Node"]` |
   | Groundwater.infiltrate | 1 | 81 | push → `"Sewer"` |
   | Sewer.make_discharge | 1 | 81 | push default; ponded → `["Land"]`, tag `"Sewer"` |
   | Foul.make_discharge | 0 | 301 | as Sewer |
   | WWTW.calculate_discharge | 1 | 75 | none |
   | Groundwater.distribute | 1 | 81 | push → `["Node", "River", "Waste"]` |
   | River.calculate_discharge | 1 | 81 | none (biochemistry when nitrate is a pollutant) |
   | Reservoir.make_abstractions | 1 | 0 | pull default |
   | Land.apply_irrigation | 1 | 111 | none (no IrrigationSurfaces) |
   | WWTW.make_discharge | 1 | 75 | push default |
   | Catchment.route | 0 | 0 | |

   `of_type` given as a string (`"Sewer"`, `"Land"`) uses Python's substring
   `in`. Phase 4's call sites already reproduce that.
3. River.distribute, in `river_discharge_order`: push
   `storage * riverrc` → `["River", "Node", "Waste"]`.
4. The mass-balance check (it never fires; wsimod-bugs.md #1) and the
   records: every arc's `vqip_out` (= `vqip_in`), the requested tanks'
   storage, and the requested surfaces.
5. `end_timestep` on every node, then every arc.

## Design

### One state tree

The state is one pytree with a group per kind of object:

- arc flows;
- receiver state (phase 4);
- the Land kernel's state (phase 3);
- node state that only the node's own functions touch: WTW `liquor`,
  FWTW `previous_pulled`, River lags and `current_depth`;
- trackers: Demand totals, `bio_in`/`bio_out`, `storage_`, and others.

Each value has one home. The garden surfaces belong to the Land kernel's
state. The network's `garden` receiver works on a copy: the copy is filled
from the Land state before the Demand step, written back to it afterwards,
and refreshed at the end of every timestep. Its parameters (capacity, area)
come from the Land parameters too, so a calibration changes both at once.

`CompiledModel.read_state(model)` reads a WSIMOD model's state at any
timestep boundary straight from its objects. `write_back` is its exact
inverse. The tests use both.

Trackers that `end_timestep` resets (Demand totals, `bio_in`, `storage_`,
and so on) are not kept, because nothing reads them across a timestep.
Every group's last row is a spare row that masked batch members write to.
It is reset every timestep.

### Node kernels

Each orchestration function becomes a kernel over a batch of nodes of one
class. It does the same operations in the same order as Python, with
phase 4's `push_distributed` / `pull_distributed` / `get_connected` for
the calls. New per-node pieces:

- **WTW:** `treat_current_input`, including the liquor blend. It divides
  by zero when the liquor and influent volumes are both zero (wsimod-bugs.md
  #16), so the division is guarded. `temp_factor` uses `pow`.
- **FWTW:** `treat_water`. Its deficit water is created from
  `previous_pulled`'s composition: a boundary inflow.
- **WWTW:** `calculate_discharge` and `make_discharge`.
- **Demand:** `get_garden_demand` (a push `get_connected` to the garden),
  house demand with the temperature blend, and the three calls.
- **Groundwater:** `infiltrate` and `distribute`. **Reservoir:**
  `make_abstractions`. **Sewer:** `make_discharge`, with `update_queue`,
  `pull_storage_exact` and the ponded push.
- **River:** `calculate_discharge` (biochemistry) and `distribute`. The
  lists `lagged_temperatures` and `lagged_total_phosphorus` become
  fixed-size buffers, oldest first, with a count. WSIMOD drops the oldest
  only when the list is longer than `max_*_lag`, so steady lengths are 21
  and 366. Sums run left to right, as Python's `sum` does, to match bit for
  bit.
- **Land:** `land_run` splits at its three pushes. One function computes
  the surfaces and offers, and the replies are applied afterwards. Only the
  impervious surface's own storage and Land's residence tanks read the
  replies, so the split is exact. The first version rejects more than one
  ImperviousSurface per Land, because each one's push would see the
  previous one's. Both models have at most one.

### Scheduling: levels

WSIMOD runs the members of a step one at a time, in `nodes_type` order.
Two members **conflict** if their footprints overlap: their own node, plus
every arc and receiver on the routes of their calls. Each member gets a
level, one more than the highest level of an earlier member it conflicts
with. Levels run in order, and each level runs as one batch. Within a
level no two members touch the same state, so each member's result is the
one it would have in Python's sequential order.

Levels per step in the large model (members → levels, widest level):

| Step | Members | Levels | Widest |
| --- | --- | --- | --- |
| Demand.create_demand | 301 | 9 | 109 |
| Land.run | 111 | 1 | 111 |
| Groundwater.infiltrate / distribute | 81 | 1 | 81 |
| Sewer.make_discharge | 81 | 1 | 81 |
| Foul.make_discharge | 301 | 43 | 25 |
| WWTW.calculate_discharge | 75 | 1 | 75 |
| WWTW.make_discharge | 75 | 69 | 2 |
| River.calculate_discharge | 81 | 1 | 81 |
| River.distribute | 81 | 81 | 1 |

That is about 210 levels per timestep. Each step's levels run as a
`fori_loop` over a padded (levels × width) member table, so program size
does not grow with the number of levels.

Every demand pulls from the one UnlimitedDistribution. Its only state is
`supplied`, a running sum that nothing reads. It is left out of the
footprints, otherwise all 301 demands would need their own level. Members
of a level add to it with a scatter-add, whose order is unspecified
(deviation D9).

### Outputs

Each timestep records what `Model.run` records before `end_timestep`:

- every arc's `vqip_out`;
- every tank's storage;
- every surface's storage and trackers. For this the Land kernel now also
  returns evaporation, precipitation, `tank_recharge` and `et0_coefficient`.

`Results.to_wsimod(record_tanks, record_surfaces, record_all)`
(`results.py`) builds `Model.run`'s `flows`, `tanks` and `surfaces` tables
from these records, with the same rows in the same order and the same
columns. That includes `record_all`'s tanks in `dir()` order, and surfaces
recorded twice when both options ask for them (wsimod-bugs.md #5).

### API

```python
cm = wsimod.compiled.compile(model, dates=None)
out = cm.simulate(params=None, state=None, start=0, n_steps=None)
flows, tanks, surfaces = out.to_wsimod(record_tanks=[...], record_surfaces=[...])
out.write_back(model)          # final state into the WSIMOD objects
step = jax.jit(cm.step)        # (params, state, t) -> (state, records)
```

## Tests

`tests/compiled/test_model.py`:

1. **Every timestep from Python's state.** Read the Python model's state,
   run one compiled timestep, and compare every state leaf and the
   recorded flows with Python's after the same timestep (`rtol` 1e-11,
   `atol` 1e-12). The small model is checked for one year, the large model
   for five steps.
2. **Free runs against the golden outputs**, with the golden test's own
   comparison (`rtol` 1e-12, `atol` 1e-9): all three tables over five years
   of the small model; flows and tanks over one year of the large model
   (`--run-large`).
3. **Levels:** no two members of a level share state, and every pair that
   does keeps WSIMOD's order (both models).
4. **Write-back:** after 30 compiled steps, the state written into a fresh
   WSIMOD model reads back bit for bit. Python then runs on from it for 10
   steps as the compiled model does.
5. **Rejection:** a Sewer → Land arc is a `CompileError`.

## Results

All under XLA's exact mode (D8):

| | Small | Large |
| --- | --- | --- |
| Every timestep from Python's state, worst relative difference | 1.5e-12 (one year) | 3e-15 (five steps) |
| Free-run flows against the golden outputs, worst relative difference | 2.6e-12 (five years) | 2.0e-13 (one year) |
| Golden test (`rtol` 1e-12, `atol` 1e-9) | passes: flows, tanks, surfaces | passes: flows, tanks (it records no surfaces) |
| Compiled run time | 0.018 ms per step | 21 ms per step |
| Python (phase 0, `record_all=True`) | 1.11 ms per step | 918 ms per step |
| XLA compile, `simulate` | about 48 s | about 19 s |

Differences do not grow over a run: the small model's worst per-year
difference stays between 6e-13 and 2.6e-12 for all five years. What remains
comes from libm (`exp` in `riverrc` and IHACRES, `pow` in WTW, Groundwater
and the Land kernel).

A single compiled run is about 44 times faster than Python on the large
model and about 60 times faster on the small one, before any batching
(phase 6).

## Follow-ups

- **Compile time.** The small model compiles more slowly than the large
  one, because it has more step kinds (FWTW, Reservoir). Exact mode about
  doubles the compile time, which affects only the tests. Wrapping the
  step in `lax.scan` costs about twice as much as compiling the step on
  its own. Lowering the XLA and LLVM optimisation levels hardly helps.
  `compile()` should switch on JAX's persistent compilation cache, so each
  model structure compiles once.
- **Parameter homes.** Node parameters are read from the WSIMOD objects,
  with derived values computed in the kernels (WTW volume constant, River
  area, garden capacity). Phase 6 should gather them into a documented,
  named parameter tree.

## Deviations

D9: `UnlimitedDistribution.supplied` is added to in batch order (see
[compile-deviations.md](compile-deviations.md)). It is never recorded and is
reset every timestep. Otherwise there are no deviations beyond D7 and D8.
