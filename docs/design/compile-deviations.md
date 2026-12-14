# WSIMOD compile: deviations from the Python model

Every deliberate difference between the compiled model and the Python
reference model is listed here, with its justification and its measured
effect on the two reference models: the single-catchment test model
(`tests/compiled/fixtures/single_catchment.py`) and the local-only large
model (`tests/compiled/model_node_4100.zip`).

A difference that isn't listed here is a bug.

## Allowed

| # | Deviation | Justification | Measured effect |
|---|---|---|---|
| D1 | `push_distributed` / `pull_distributed` become an exact, preference-weighted, capacity-capped water-filling with a fixed `n_receivers` rounds | Computes the fixed point the Python `MAXITER = 5` loop converges to. Differs only when Python hits `MAXITER` (which it already reports as a warning) or within float tolerance. | TBD (phase 4) |
| D2 | Check-then-set handshakes merge into a single transfer | In a fixed model the check is a pure function of current state, so evaluating it separately adds nothing | TBD (phase 4) |
| D3 | Floating-point operation order differs | Results agree within tolerance, not bit for bit | TBD (phase 5) |
| D4 | Nodes of the same type in one phase are vectorised within colour groups | Equivalent to Python's sequential order whenever nodes don't compete for a receiver's capacity. The colouring guarantees nodes in one group don't. | TBD (phase 5) |
| D5 | The per-timestep mass-balance check is replaced by conservation by construction | All fluxes go through `transfer` / `boundary_*` / `transform`, which conserve mass structurally. `debug=True` keeps an audit. | n/a |
| D6 | `smooth=τ > 0` relaxes `min`/`max`/thresholds | Opt-in only, for gradient-based calibration. Off (`smooth=0`) in all equivalence tests. | n/a (opt-in) |
| D7 | Subnormal floats (magnitude below about 2.2e-308) are flushed to zero, including intermediate results (a product of a 1e-299 concentration and a 1e-12 volume) | XLA on CPU flushes subnormals for speed. They never arise in a physical quantity of a real model: they would be volumes or masses 300 orders of magnitude below anything meaningful. | None on the reference models (expected); found by property tests with generated inputs |

## Not allowed

- Changing the order of phases, or first-come-first-served use of shared
  capacity between colour groups. These are model semantics, not quirks.
