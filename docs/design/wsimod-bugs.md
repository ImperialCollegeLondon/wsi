# WSIMOD bugs and quirks found during the compile work

A running list of problems in WSIMOD itself (not in the compiled backend)
found while building and testing `wsimod.compiled`. None are fixed on this
branch. Line numbers refer to the source at commit `db4bc19`.

"Hit?" says whether either reference model (the single catchment test model
or the large model) triggers it.

| # | Area | Summary | Hit? | Found |
| --- | ------ | --------- | ------ | ------- |
| 1 | Model | System mass-balance check never fires | yes (silently) | phase 0 |
| 2 | Model | `reinit()` fails on a model that hasn't run | yes | phase 0 |
| 3 | Model | `load` with `unified_data_file` doesn't set dates | yes | phase 0 |
| 4 | Model | River discharge order depends on the hash seed | yes (≤4e-16) | phase 0 |
| 5 | Model | `record_all` plus `record_surfaces` records surfaces twice | yes | phase 2 |
| 6 | Tests | `test_example_files` fails on paths with spaces | yes | phase 0 |
| 7 | Land | `Land.push_set_sewer` refers to a missing attribute | no | phase 2 |
| 8 | Land | Default `ET_depletion_factor=1` can divide by zero | no (avoided) | phase 2 |
| 9 | Land | NutrientPool parameter dicts shared by every pool | yes (latent) | phase 2 |
| 10 | Land | `quick_interp` bisects unsorted crop calendars | yes | phase 2 |
| 11 | River | `River.pull_check_fp` is broken | no | phase 2 |
| 12 | Distribution | `UnlimitedDistribution` ignores `leakage` | yes | phase 2 |
| 13 | Distribution | `apply_overrides` re-wraps leakage handlers | no | phase 2 |
| 14 | WTW | `FWTW` never resets `current_input` and `solids` | yes (harmless) | phase 2 |
| 15 | Demand | `ResidentialDemand` renames its class to "Demand" | yes | phase 0 |
| 16 | General | Unguarded divisions by zero | no | phase 2 |
| 17 | Model | Model settings are process-wide globals | yes | phase 2 |
| 18 | Land | Growing surfaces take dissolved nutrients out of the pools twice | yes | phase 3 |
| 19 | Land | Duplicate of 7 | — | phase 3 |

## Details

1. **The system mass-balance check in `Model.run` never fires**
   (`model.py` 1038-1060, from commit `b98194d`, 2022-11-01).
   `largest = max(sys_in[v], sys_in[v], sys_in[v])`, and `in_10`, `out_10`
   and `ds_10` are all computed from `sys_in[v]`, so the test reduces to
   `-sys_in[v] > FLOAT_ACCURACY` and is never true. The intended code
   presumably uses `sys_in`, `sys_out` and `sys_ds`. Node-level checks are
   unaffected.
2. **`Model.reinit()` fails on a model that hasn't run yet.** Decay tanks
   look up temperature at `t=None` (`KeyError: ('temperature', None)` in
   `DecayObj.make_decay`).
3. **`Model.load` with a `unified_data_file` doesn't set `model.dates`**
   when the config has no `dates` key, so `model.run()` without explicit
   dates fails.
4. **The river discharge order depends on Python's hash seed.**
   `Model.assign_upstream` (`model.py:800`) builds each upstreamness level
   from a `set`, and `Model.load` recomputes the order, ignoring the saved
   `river_discharge_order`. In the large model 46 of 81 positions differ
   between `PYTHONHASHSEED=0` and `1`; results differ by floating-point
   summation order only (at most 4e-16 relative).
5. **`record_all=True` records every surface, and `record_surfaces`
   records the listed ones again** (`model.py` 1081 and 1119), so they
   appear twice per timestep in the surface results.
6. **`tests/test_example_files.py` fails when the repo path contains a
   space**: it passes the YAML path to the `wsimod` CLI unquoted.
7. **`Land.push_set_sewer` cannot run.** It is Land's `"Sewer"` push-set
   handler (`land.py:133`), used by a Sewer's flood push to Land
   (`sewer.py:236`). It loops to the first ImperviousSurface and then calls
   `self.surface.push_storage` (`land.py:262`), but Land has no `surface`
   attribute (only `surfaces`, and surfaces have `.surface`), so any
   Sewer → Land push raises `AttributeError`. Neither reference model has
   such an arc. **For the compiled version:** the frontend should reject
   Sewer → Land arcs rather than give them a meaning Python never had.
8. **`GrowingSurface`'s default `ET_depletion_factor=1` can divide by
   zero.** `calc_crop_cover` (`land.py` 1560-1568) divides by
   `(1 - ET_depletion_factor) * total_available_water` once the root zone
   depletion reaches the readily available water. With the default of 1
   this raises `ZeroDivisionError` when the soil dries to wilting point.
   Found when adding a GardenSurface to the test model; the test model now
   sets 0.5.
9. **`NutrientPool` parameter dicts are mutable default arguments**
   (`degrhpar`, `dishpar`, `minfpar`, `disfpar`, `immobdpar`,
   `fraction_manure_to_dissolved_inorganic`, `fraction_residue_to_fast`;
   `nutrient_pool.py` 17-23). Every pool built with the defaults shares one
   dict object (all 2,487 in the large model), and `apply_overrides`
   updates them in place, so overriding one pool changes every pool, and
   every pool created afterwards in the same process. This leaked between
   tests in `tests/compiled` until the test gave the object its own copies.
   `Surface.pollutant_load`, `Surface.data_input_dict` and
   `DecayTank.decays` have the same pattern.
10. **`quick_interp` uses `bisect_left` on unsorted lists.** Crop calendars
    `[0, sowing_day, harvest_day, harvest_day + 1, 365]` are unsorted for
    autumn-sown crops (sowing after harvest) and for "never sown" (`-1`).
    That covers 1,001 of 2,376 Growing and all 111 Garden calendars in the
    large model. For autumn-sown crops this appears to give zero crop cover
    all season.
11. **`River.pull_check_fp` (`storage.py` 938-949) returns a tuple, not a
    VQIP**, and refers to the missing attribute `self.river_tank`. It is
    registered for the `("RiparianBuffer", "volume")` tag and would raise if
    called.
12. **`UnlimitedDistribution` ignores `leakage`.** `Distribution.__init__`
    installs leakage-decorated pull handlers (`distribution.py` 130-140);
    `UnlimitedDistribution.__init__` then replaces both (174-177). The large
    model sets `leakage=0.35`, which has no effect.
13. **`Distribution.apply_overrides` (`distribution.py:152`) wraps the
    already decorated leakage handlers again on every call**, and the
    leakage decorators change the caller's VQIP in place
    (`vqip["volume"] /= ...`, lines 40 and 91).
14. **`FWTW` replaces WTW's `end_timestep`**, so `current_input` and
    `solids` are never reset. Both are overwritten before being read, so
    results are unaffected.
15. **`ResidentialDemand.__init__` sets `self.__class__.__name__ =
    "Demand"`** (`demand.py:214`), renaming the class itself for every
    instance. Orchestration relies on it (`model.py:193` finds
    `create_demand` by that name).
16. **Divisions by zero that the reference models never reach.** Python
    would raise: the WTW non-additive liquor blend divides by
    `liquor.volume + influent.volume * liquor_multiplier["volume"]`
    (`wtw.py` 176-182); `GrowingSurface.pull_storage` (`land.py` 1460-1484)
    divides by nitrate + ammonia + nitrite; `soil_pool_transformation`
    (`land.py:1758`) by nitrate + ammonia.
17. **Model settings are process-wide globals.** `Model.load`
    (`model.py` 232-241) writes the config's pollutants and
    `float_accuracy` into `wsimod.core.constants`, and nothing restores them,
    so every model built later in the same process inherits them. The large
    model sets `FLOAT_ACCURACY = 1e-9` (default 1e-11); after loading it,
    the small test model's results changed (60 values in the flows, e.g. a
    pollutant flow of 0.19 becoming 0). The tests now save and restore
    `constants` around each test. **For the compiled version:** compile
    must record `FLOAT_ACCURACY` and the pollutant lists as part of the
    compiled structure rather than reading the globals at run time.
18. **Growing surfaces take dissolved nutrients out of the pools twice.**
    In `ihacres` (`land.py` 995-996), `subsurface_flow` and `percolation`
    are pulled with `GrowingSurface.pull_storage`, which already takes the
    same proportion out of the dissolved inorganic and organic pools
    (`extract_dissolved`, `land.py:1458`). Then
    `effective_precipitation_flushing` (an inflow, `land.py` 1605-1645)
    takes the N and P those flows carry out of the same pools again. The
    soil-water tank loses the nutrients once and the pools lose them twice
    (clamped at zero by `NutrientStore.extract`). The pools therefore run
    lower than the water they describe, and every later pull uses the
    depleted pools. Infiltration excess carries no pollutants, so its part
    of the flushing is always zero. The compiled kernel reproduces this
    behaviour.
19. Duplicate of 7 (logged twice; the details are under 7).
