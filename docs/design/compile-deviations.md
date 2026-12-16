# WSIMOD compile: deviations from the Python model

Every deliberate difference between the compiled model and the Python
reference model is listed here, with its justification and its measured
effect on the two reference models: the single-catchment test model
(`tests/compiled/fixtures/single_catchment.py`) and the local-only large
model (`tests/compiled/model_node_4100.zip`).

A difference that isn't listed here is a bug.

## Allowed

| # | Deviation | Justification | Measured effect |
| --- | --- | --- | --- |
| D1 | `push_distributed` / `pull_distributed` become an exact, preference-weighted, capacity-capped water-filling with a fixed `n_receivers` rounds | Computes the fixed point the Python `MAXITER = 5` loop converges to. Differs only when Python hits `MAXITER` (which it already reports as a warning) or within float tolerance. | **Not taken** (phase 4): distribution replays WSIMOD's rounds, `MAXITER` included, exactly. The cap often leaves water unsent, and results depend on it. |
| D2 | Check-then-set handshakes merge into a single transfer | In a fixed model the check is a pure function of current state, so evaluating it separately adds nothing | **Not taken** (phase 4): checks and sets are replayed separately, in WSIMOD's order. |
| D3 | Floating-point operation order differs | Results agree within tolerance, not bit for bit | Phase 4: none in distribution, which keeps WSIMOD's order (see D8 for XLA's own reordering). Phase 5 for the full model. |
| D4 | Nodes of the same type in one phase are vectorised within colour groups | Equivalent to Python's sequential order whenever nodes don't compete for a receiver's capacity. The colouring guarantees nodes in one group don't. | TBD (phase 5) |
| D5 | The per-timestep mass-balance check is replaced by conservation by construction | All fluxes go through `transfer` / `boundary_*` / `transform`, which conserve mass structurally. `debug=True` keeps an audit. | n/a |
| D6 | `smooth=τ > 0` relaxes `min`/`max`/thresholds | Opt-in only, for gradient-based calibration. Off (`smooth=0`) in all equivalence tests. | n/a (opt-in) |
| D7 | Subnormal floats (magnitude below about 2.2e-308) are flushed to zero, including intermediate results (a product of a 1e-299 concentration and a 1e-12 volume) | XLA on CPU flushes subnormals for speed. They never arise in a physical quantity of a real model: they would be volumes or masses 300 orders of magnitude below anything meaningful. | None on the reference models (expected); found by property tests with generated inputs |
| D8 | XLA:CPU rounds differently from Python: it contracts `a*b + c` into a fused multiply-add, and its algebraic simplifier rewrites expressions, e.g. `(a / b) / c` into `a / (b * c)`. `exp` and `pow` come from a different libm. | Both are within an ulp per operation and make the kernels faster. Exact mode is available for testing: `XLA_FLAGS="--xla_disable_hlo_passes=algsimp --xla_cpu_max_isa=AVX"` (x86; the ISA limit removes FMA), set before JAX starts. The compiled tests run in exact mode (`tests/compiled/conftest.py`); production uses XLA's defaults, because exact mode costs about 30% of kernel run time and 20% of compile time (Land kernel, 14.6k batched steps: 35 vs 27 ms). | Exact mode: distribution is bit for bit on both models and 400 random calls; Land differs only through libm (about 250 of 250k values, at most 8e-13 relative). Default mode: 821 of 1,000 random distribution calls differ in the last bits, all but one by under 1e-12 relative to the amounts involved. The exception (8.7e-9) is a 6e-9 pull blended from flows of order 1–10, where one ulp of a flow is already 1e-7 of the amount. |
| D9 | `UnlimitedDistribution.supplied`, a running total of what it has supplied this timestep, is summed in a different order when several callers in one level pull from it | It is a tracker that only the mass-balance check reads (which never fires, wsimod-bugs.md #1), and `end_timestep` resets it. Leaving it out of the scheduling footprints lets the large model's 301 demands run in 9 levels instead of 301. | None on any output: `supplied` is not recorded and is reset every timestep. Within a step it can differ in the last bits. |

## Not allowed

- Changing the order of phases, or first-come-first-served use of shared
  capacity between colour groups. These are model semantics, not quirks.
