# WSIMOD compile: phase 3, the Land kernel

Code: `wsimod/compiled/land.py`. Tests: `tests/compiled/test_land.py`, with
the recording harness `tests/compiled/land_trace.py`.

## What the kernel covers

One `Land.run` for every Land node at once:

- the surfaces, vectorised by class: ImperviousSurface, PerviousSurface, and
  GrowingSurface and GardenSurface (one shared kernel);
- the growing surfaces' nutrient pools: the soil pool transformations,
  erosion, and adsorption with its Newton–Raphson loop;
- routing to Land's three residence tanks;
- Land's percolation and runoff pushes.

It also gives `garden_irrigation_demand`, the push check that Demand nodes
send to a GardenSurface.

`Land.apply_irrigation` needs no kernel. Only IrrigationSurface adds a
function to `irrigation_functions`, and the frontend rejects that class, so
for every supported model the call does nothing.

Each kernel function reproduces the WSIMOD method it is named after. It
does the same floating-point operations in the same order, and each Python
`if` becomes a `jnp.where`. Branches that are not taken are guarded so they
cannot produce NaN values or gradients.

The function sequence is fixed for each class, as WSIMOD builds it in
`__init__`. Per-surface differences are masks:

- `has_data`: the surface has deposition data;
- `has_load`: the surface has a `pollutant_load`.

## Boundary with the rest of the model

Interactions with other nodes are inputs to the kernel (`externals`). In the
full model, phase 4's distribution will supply them.

| Input | Shape | Python source |
| --- | --- | --- |
| `sewer_reply` | per ImperviousSurface | what `push_distributed(..., of_type=["Sewer"])` returned in `push_to_sewers` |
| `percolation_reply` | per Land | what the push to `["Groundwater"]` returned |
| `runoff_reply` | per Land | what the push to `["River", "Node"]` returned. Zero when no runoff was offered |

The kernel's outputs include what it offered: `sewer_offer`,
`percolation_offer`, `runoff_offer` and `runoff_offered`.

Garden irrigation arrives before `Land.run`, because Demand runs first in
the orchestration. It is a plain forced push into the garden's storage, so it
belongs to the phase 4 coupling.

## Ordering

Surfaces push into Land's tanks in WSIMOD's surface order. The kernel loops
over surface positions (at most the largest surface count of any Land) and
vectorises over Lands at each position. The sums therefore add the same
terms in the same order as Python.

## How it is tested

`trace_land` runs the model with the same loop as `Model.run`. At every
timestep it records:

- the state of every Land just before and just after the `{"Land": "run"}`
  step, read straight into the kernel's state layout (`LandReader`) and
  stacked over time;
- each Land's `push_distributed` calls: what was offered and what came back;
- every garden demand check, with the garden's state at the time.

The tests are:

1. **One step from Python's state, every timestep.** The kernel starts from
   Python's state before `Land.run`, is given Python's replies, and must
   reach Python's state after it: every surface storage, nutrient pool, crop
   state and residence tank. The kernel's offers must also match Python's
   pushes. Tolerance: componentwise `rtol = 1e-11` relative to the larger of
   the before and after values, plus `atol = 1e-13`.
2. **Free run (small model).** The kernel starts from the initial state
   only. Between steps it adds what other nodes did to Land (garden
   irrigation), and must stay within 1e-9 of Python over the five years.
3. **Garden demand.** Every recorded check is compared with the kernel's
   demand.

Given Python's states, the steps are independent, so test 1 runs them in
batches of 128 with one vmapped call (`LandModel.step_at_fn(batched=True)`)
and compares whole arrays. The large model's trace is cached in
`tests/compiled/golden/local/land_trace_large.npz`, which git does not track.
The cache is keyed on:

- the WSIMOD source (excluding `wsimod/compiled`) and the harness;
- the zip's size and modification time;
- the dates;
- the kernel's layout (pollutants, Land and surface order).

A rerun therefore skips the Python run unless one of these has changed.

The small model exercises every surface class. Over its 1826 steps it also
covers:

- nonzero sewer, percolation and runoff replies;
- steps with no runoff to offer;
- crops that are both unsown (`days_after_sow` is `None`) and growing;
- 5224 nonzero garden demands.

Results:

- small model: all checks pass. The worst one-step difference is about
  1e-12 relative, in the dissolved inorganic P pool (the adsorption
  iteration) and at subtractions that cancel;
- large model (`--run-large`, one year, 2,598 surfaces): all checks pass.
  The first run takes about 6 minutes, of which about 5.5 are the Python run
  being recorded. With the cache, a rerun takes about 50 s: 33 s to load and
  analyse the model, and 14 s for the kernel to compile and check all 365
  steps.

## Differences from Python

Apart from floating-point order (D3) and subnormals (D7), the kernel
differs from Python only where Python raises an exception:

- `quick_interp`: when the insertion point is past the end of the calendar
  (Python `IndexError`), the kernel uses the last entry. When two calendar
  dates are equal (Python `ZeroDivisionError`), the kernel uses the left
  value.
- The divisions listed in [wsimod-bugs.md](wsimod-bugs.md) #16 give 0
  instead of raising.

The kernel reproduces bug #18 (growing surfaces take dissolved nutrients
out of the pools twice) rather than fixing it.

## Additions to earlier phases

- `Structure.settings`: each object's structural settings that have plain
  values. The kernel reads loop bounds such as `adsorption_nr_maxiter`
  from here.
- `capture.capture_objects`: `capture` restricted to some objects (whole
  subtrees).
- `LandModel.state_from(values, meta)` builds the kernel state from
  captured values. `LandModel.state_paths(state)` goes the other way.

## Findings for later phases

- **Sewer → Land arcs** cannot run in Python (wsimod-bugs.md #7). Phase 4's frontend
  should reject them.
- **The adsorption loop** runs `max(adsorption_nr_maxiter)` iterations for
  every surface, with masks for surfaces that have converged or reached
  their own `adsorption_nr_maxiter`. Its gradient is the unrolled loop's gradient. Phase 7 should check
  whether the implicit-function gradient is better.
- **`days_after_sow`** is a count that is `None` until sowing, stored as
  -1. Its updates are integer steps, so it carries no gradient.
