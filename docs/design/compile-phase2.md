# WSIMOD compile: phase 2 findings

Classifying every attribute of the first-version classes (see `specs.py`)
meant reading each class's code path in detail. This file records what that
turned up that later phases must handle. Line numbers refer to the WSIMOD
source at commit `db4bc19`.

## Parameters: independent, derived, mirrored, unused

The compiled parameters are the model's **independent** parameters: the
values a user sets, with the same names `apply_overrides` uses. Everything
WSIMOD computes from them is excluded and recomputed, so calibrating one
input moves everything that depends on it, exactly as an override would.
`tests/compiled/test_derived.py` checks every formula and mirror against
WSIMOD: at construction, and after changing each input through
`capture.restore` versus `apply_overrides`.

- **Derived** (`Spec.derived`, a formula per attribute):
  - surfaces: `capacity = area * depth`; `depth` from `pore_depth`
    (Impervious), the physical soil depth × `total_porosity` (Pervious) or
    `rooting_depth × total_porosity` (Growing, Garden);
    `field_capacity_m`, `wilting_point_m`,
    `subsurface_coefficient = 1 - percolation_coefficient`;
  - Growing and Garden: the crop calendar and cover stages from
    `sowing_day`, `harvest_day`, `crop_cover_max`, `ground_cover_max`;
    `autumn_sow`; total and readily available water;
  - NutrientPool: the three complementary fractions (`1 - x`);
  - WTW: `process_parameters["volume"]` from `_percent_solids` and
    `_liquor_multiplier["volume"]` (a derived dict entry);
  - River: node and tank `area = length * width`, `capacity` always
    unbounded (a parent deriving its child's attributes, `"tank.area"`).
- **Virtual parameters** (`Spec.virtual`): PerviousSurface stores only the
  porosity-scaled depth, but its overrides take the physical depth, so the
  physical depth is a parameter, `soil_depth = depth / total_porosity`.
- **Mirrors** (`Spec.mirrors`): where a node keeps a copy of its tank's
  value, the tank's value is the parameter and the node's copy is rewritten
  from it: Storage `capacity`/`area`/`datum`; Sewer `capacity`,
  `chamber_area`, `chamber_floor`; WWTW and FWTW `*_storage_*`; Land's three
  `*_residence_time`. Groundwater's `residence_time` is its own (its tank is
  a plain Tank).
- **Unused** (`Spec.unused`): inputs WSIMOD never reads are left out of the
  compiled model so calibration can't tune values that do nothing:
  `UnlimitedDistribution.leakage` (wsimod-bugs.md #12),
  `ResidentialDemand.constant_demand` (only read by the `get_demand` it
  overrides), River `depth`, `bulk_density` and its dead `T_*_days` lists.
  This will be revisited with custom node support.

## State that looks like a tracker

- `GardenSurface.evaporation`/`precipitation`: demand runs before Land, so
  the garden irrigation demand at step t reads step t-1 values.
- `WWTW.treated` is cleared in `make_discharge`, not `end_timestep`; it is
  only a tracker under the default orchestration, so it is state.
- `Surface.total_decayed`, `River.current_depth`, `FWTW.previous_pulled` and
  `GrowingSurface.crop_cover`/`ground_cover`/`days_after_sow` carry over
  between steps. `days_after_sow` is `None` before the first sowing, and
  `None` and `0` behave differently, so it is captured with `-1` for `None`.

## Other decisions

- **Arc metadata.** `Arc.__init__` copies extra keyword arguments into its
  `__dict__` (`arcs.py:52`), so config keys such as the large model's
  `wb_id` become attributes. The Arc spec allows extra attributes holding
  plain values; Arc code never reads them.
- **The small model now runs the nitrate code.** It has the nitrogen
  pollutants, an arable GrowingSurface (with fertiliser, manure and an
  initial soil store) and a GardenSurface irrigated by the Demand, so River
  biochemistry, the nutrient pools, the nitrite step and garden irrigation
  are covered by the tracked tests, not only by the local large model.

## Frontend

`frontend.analyse(model, dates)` returns the `Structure`, `Forcing`, state
and parameters (`wsimod/compiled/frontend.py`).

- **Schedule from `model.nodes_type`, not class names.** `Model.run` calls
  each orchestration entry on `model.nodes_type[key]` in insertion order, and
  the keys are the type names nodes were added under: the large model has a
  "Foul" entry (301 Sewers) and a "Distribution" type, and ResidentialDemand
  is "Demand". Each `Step` records the key, the method and the node indices
  in that order. A step is supported if `(exact class, method)` is in
  `SUPPORTED_STEPS`, so a user's own orchestration list works as long as
  every step is one the backend implements.
- **Order is semantics.** Each node's `in_arcs`/`out_arcs` order (which
  decides distribution order) and the node order within each step are
  recorded as index tuples.
- **Deterministic river order.** Rivers are sorted by WSIMOD's upstreamness
  level (recomputed without sets), ties by name. In the large model 52 of 81
  positions differ from a given process's hash-dependent order; results
  differ only by summation order (wsimod-bugs.md #4). A hand-set order that
  isn't an upstreamness order is kept as given.
- **Settings captured at compile time.** `FLOAT_ACCURACY` and the VQIP
  layout are part of the structure (wsimod-bugs.md #17). The layout must hold
  exactly the model's pollutants: choosing the VQIP means choosing the
  pollutants when the model is built.
- **Forcing.** Node data is daily, keyed `(var, Timestamp)`; surface data is
  monthly, keyed `(var, Period)`. Both become arrays over the simulated dates
  (daily) or the months they span (monthly, with a `month_index` per date).
  Shared data dicts are read once. Missing values are NaN and counted:
  WSIMOD would only fail if it read them. Large model, one year: 715 daily
  and 30,510 monthly series, nothing missing; `analyse` takes 6 s (loading
  the model takes 25 s).
- **Rejected, with every problem listed in one `CompileError`:**
  unsupported classes; unsupported orchestration steps; any method, handler,
  mass-balance or function-list entry that isn't WSIMOD's own function
  (monkeypatches, lambdas from user code, WSIMOD extensions, and patched
  methods on the supported classes themselves); surface function lists that
  differ from what WSIMOD's constructors build; decay; IrrigationSurfaces;
  a layout without the model's pollutants.
- **Handler tables** are recorded per node (`{tag: function name}`). The
  patch check proves they are WSIMOD's own functions; phase 4 checks they
  are the ones the kernels implement.

## For the kernels (phases 3-5)

- **Fixed-shape buffers.** River's `lagged_temperatures` and
  `lagged_total_phosphorus` grow to `max_*_lag + 1` (21 and 366) and are
  divided by 10, 20 and 365 regardless of length, so zero-padded ring buffers
  give the same values. Summation order differs (deviation D3).
- **Crop calendars.** `quick_interp` uses `bisect_left` on lists that are
  often unsorted (1,001 of 2,376 Growing and all 111 Garden calendars in the
  large model). The kernel must reproduce Python's exact binary-search path;
  `jnp.interp` and `searchsorted` would not match. Sow and harvest tests use
  the raw day of year, interpolation a leap-adjusted one, so the forcing
  needs day-of-year and leap-year arrays.
- **Data-dependent control flow.** River biochemistry and the nitrate
  processes have early returns, and `adsorption` runs a Newton–Raphson loop
  with up to 20 iterations and a tolerance break. These become `jnp.where`
  and a fixed-iteration loop with a converged mask.
- **Divisions by zero that Python never hits in the reference runs**
  (it would raise; JAX would give NaN; wsimod-bugs.md #16). Each needs a
  guard.
- **Order dependence.** Each Demand's garden check sees the garden tank after
  earlier Demands' pushes, so results depend on Demand order. Only the last
  GardenSurface on a Land gets the irrigation handlers.
- **Function lists.** Surfaces' `inflows`/`processes`/`outflows` depend on
  the pollutants (nitrate, nitrite) and the surface data (`nhx-dry`). The
  frontend must check each list against the known combinations.
- **Pollutant names.** River and Growing biochemistry assume `ammonia`,
  `nitrate`, `phosphate`, `org-phosphorus`, `org-nitrogen`, `temperature`.
  `ResidentialDemand.pollutant_load` must contain every pollutant.

## WSIMOD bugs

Bugs found along the way are tracked in [wsimod-bugs.md](wsimod-bugs.md).
