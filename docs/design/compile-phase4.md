# WSIMOD compile: phase 4, distribution, arcs and tanks

Status: **plan**, written before implementation.

## What WSIMOD does

Nodes exchange water through four messages sent along arcs: push check,
push set, pull check and pull set. A node answers each message with the
handler registered for the message's tag. Callers use
`push_distributed` / `pull_distributed`:

- **One arc in that direction:** the caller sends the whole request down
  that arc (if `of_type` allows its receiver).
- **Otherwise:** a loop of at most `MAXITER` (5) rounds. Each round:
  1. `get_connected` checks every allowed arc: what the arc can carry, given
     its spare capacity and the receiver's check. Amounts below
     `FLOAT_ACCURACY` count as 0.
  2. The remaining request is split in proportion to `available ×
     preference`. On the first push round, if the request exceeds the total
     available, the split is in proportion to `available` alone.
  3. The arcs are sent their shares in order, each seeing the state left by
     the ones before.

Junction `Node`s forward messages: a push set into a junction becomes the
junction's own `push_distributed`, and a check into a junction becomes the
sum of checks on its out arcs. Messages therefore recurse through chains of
junctions.

Measured in the large model (one step, 20-step average):

| | Count |
| --- | --- |
| Junction pushes (recursive) | ~3,100, nested up to 46 deep |
| `send_push_check` | ~45,000 (a check at the top of a chain re-checks the whole chain) |
| `get_connected` | ~2,700 |
| Push rounds per multi-arc caller | 1–5 |

Unrolling this at trace time would give roughly a million operations per
step, so the kernel has to restructure the work while keeping WSIMOD's
results.

## Structure of the reference models

Checked on both models:

- Every junction has exactly one out arc, so a push into a junction follows
  a fixed **path** of junctions to a terminal receiver. In the large model
  that is always the single Waste, up to 45 junctions down.
- No arc that touches a junction has a capacity limit.
- The only pull through a junction is the small model's
  Demand → Distribution Node → FWTW, one junction deep.
- No River has River or Node upstream, so River's upstream pull
  (`pull_check_river`, `pull_set_river`) is always empty.
- Every arc is a plain `Arc`. Preferences vary widely, from 1e-10 to 1e10.

## Design

### Routes

At compile time, every arc gets a **route**: the path from that arc through
pass-through junctions to a terminal receiver. Each junction on the path
applies its `of_type` filter. A filtered-out junction, like the small
model's Distribution Node refusing to push to a Demand, ends the route
with a "reject" terminal.

A push along a route is replayed exactly, as WSIMOD's recursion does it:

1. **Checks.** WSIMOD runs all of them before any state changes. Each one
   is a min of arc spare capacities and the terminal's check. Suffix
   minimums along the path give every level's check at once (min is exact
   in floating point).
2. **Forward pass.** At each level, the amount refused by capacity
   (`v_change_vqip`) and the amount passed on (`extract_vqip`).
3. **Terminal set.**
4. **Backward pass.** At each level, the reply is the downstream reply plus
   the refused amount. The arc's `flow_in` and `vqip_in` grow by what it
   actually passed.

Paths are padded to the longest route and run as two scans, so the program
size does not depend on route length.

The first version rejects (`CompileError`, deferred to phase 8):

- junctions with more than one out arc that are reached by pushes;
- pulls through junctions with more than one in arc;
- River upstream pulls;
- Sewer → Land arcs (wsimod-bugs.md #7).

### Terminal receivers

A receiver's handler for a tag is one of a fixed set of **kinds**. Each kind
has an array kernel for its check and its set:

| Kind | Push check / set | Pull check / set | Nodes |
| --- | --- | --- | --- |
| deny | 0 / refuse all | 0 / nothing | Demand, Waste (pull), Land (default) |
| deny_empty | | | a junction with no arc to forward along |
| accept | unbounded, or the request / accept | | Waste; River's push check |
| river | | | River: force push into its tank; pull check and set with `mrf` and `riverrc` |
| storage | `Tank.get_excess` / `Tank.push_storage` | `Tank.get_avail` / `Tank.pull_storage` | Groundwater, Reservoir |
| sewer | `QueueTank` excess / push with `pipe_time` (`push_set_sewer`) or `pipe_timearea` (`push_set_land`, tags Land and Demand) | | Sewer |
| wwtw | spare throughput + stormwater tank / `push_set_sewer` | | WWTW |
| fwtw | | service reservoir | FWTW |
| reuse | | `treated` / `pull_set_reuse` | WWTW (pull) |
| unlimited | | unbounded / supplies the request | UnlimitedDistribution |
| garden | irrigation demand / forced push | | Land, tag `("Demand", "Garden")` |

Handlers are chosen from the frontend's handler table, by the qualified
names of the functions WSIMOD registered. An unknown handler is a
`CompileError`.

### Distribution calls

A **call site** is a (caller class, function, `of_type`, tag) that WSIMOD
code uses, for example Land.run's percolation push to `["Groundwater"]`. For
each caller it fixes, at compile time:

- the allowed arcs, in WSIMOD's order;
- whether the one-arc fast path applies.

`push_distributed` and `pull_distributed` are kernels over a batch of
callers. They run `MAXITER` masked rounds with the same thresholds and
operation order as WSIMOD, including the first-round capacity split. Within
a round they send to each arc in turn (padded to the largest arc count).
WSIMOD's iteration cap is kept rather than replaced by an exact
water-filling solution, because the cap can leave water unpushed and
Python's results depend on it.

### State

Each kind of state is one array, with a row per object plus a spare row
that masked writes go to:

- arcs: `flow_in`, `vqip_in`, `vqip_out`, `flow_out`;
- Tanks: storage;
- QueueTanks: storage, active storage, and the internal queue as
  (n, slots, L);
- node fields the receivers use: WWTW `current_input`, FWTW `total_pulled`,
  UnlimitedDistribution `supplied`.

Kernels for a batch of callers gather the rows they need, compute, and
scatter the results back. Phase 5 schedules callers so that a batch never
contains two callers that touch the same state. Within a batch the scatters
are therefore disjoint, and the result is the same as WSIMOD's sequential
order.

### Tanks

`tanks.py` holds array versions of Tank (`get_avail`, `get_excess`,
`push_storage`, `pull_storage`, `pull_pollutants`, `pull_ponded`,
`evaporate`), ResidenceTank (`pull_outflow`), and QueueTank (`push_storage`
with travel time, `pull_storage`, `pull_storage_exact`, active storage). The
QueueTank's internal `AltQueueArc` is modelled too: its queue as a fixed
number of slots, `update_queue`, and the end-of-step shift.

The queue length is static: the largest `pipe_time` and `pipe_timearea`
key, plus one. The phase 3 Land kernel's tank helpers move here.

## Tests

1. **Tanks** (`test_tanks.py`): hypothesis sequences of Tank,
   ResidenceTank and QueueTank operations against WSIMOD's tanks, exact
   apart from D7. Amounts are 0 or at least 1e-12, so that products stay
   out of the subnormal range.
2. **Random states** (`test_network.py::test_random_network`): one WSIMOD
   network has every receiver kind:
   - push targets reached directly, through junction chains, through a
     junction that refuses its receiver, and two routes ending at one
     receiver;
   - a caller pushing to sewers with each sewer tag;
   - pull sources of every pull kind, including through junctions.

   Each of 400 seeded cases randomises arc capacities (unbounded, zero or
   binding), preferences (including 1e10 and 1e-10), arc flows already
   used, every receiver's state and parameters, the amount (including 0
   and amounts near `FLOAT_ACCURACY`) and `of_type`. It then makes one
   call in WSIMOD and replays it. Capacities bind in about a third of the
   calls, and many exhaust `MAXITER`.
3. **Replay from both models** (`test_replay_small_one_year`,
   `test_replay_large`): `net_trace.py` records every top-level
   distribution call of a Python run (arguments, reply, and the state of
   its footprint before and after: the flows of the arcs on its routes and
   the receivers they end at). Each call is replayed from a blank state
   holding only its footprint.

The replay pads each call's arcs to a power of two (at least 16). That cuts
compilations and checks that padded arcs, which phase 5 relies on, change
nothing.

## Results

All results are under XLA's exact mode (D8):

- small model, one year: every call matches bit for bit (10 s);
- large model, five steps: every call matches bit for bit (57 s,
  `--run-large`);
- random states: 400 calls in the suite, and 2,000 in a one-off run, all
  bit for bit (10 s).

Under XLA's default mode, results differ in the last bits (D8).

Notes for phase 5:

- Garden parameters (capacity, area) are read from the WSIMOD objects. In
  the full model they must come from the Land kernel's parameters, so that
  both use one value.
- The kernels take a batch of callers. The replay tests use batches of
  one, so phase 5's scheduling must be tested with real batches.

## Deviations

D1 (water-filling) and D2 (merged check and set) are not taken:
distribution is replayed exactly. Testing found one new deviation, D8: XLA
contracts and rewrites floating-point expressions. With it turned off, the
kernels match WSIMOD bit for bit. See
[compile-deviations.md](compile-deviations.md).
