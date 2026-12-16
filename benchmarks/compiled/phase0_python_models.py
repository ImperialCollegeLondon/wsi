"""Phase 0: time and profile the Python WSIMOD reference on two models.

- small: the single-catchment test model (tests/compiled/fixtures), 11 nodes.
- large: tests/compiled/model_node_4100.zip, 1,427 nodes, 3,280 arcs,
  2,598 surfaces (mostly GrowingSurface), 12 pollutants. Local only (not
  tracked in git); skipped if the zip isn't present.

They stress different parts of WSIMOD: the small model is dominated by
per-timestep overheads and the network protocol, the large one by land
surface processes and network size.

For each model it reports load time, ms per timestep with and without
recording, and a breakdown of `Model.run` by its direct callees (exact, from
cProfile caller edges), plus the top functions by self time.

    python benchmarks/compiled/phase0_python_models.py [--large-steps 365]

The large model takes about 0.8 s per timestep, so it is timed over one year
(365 steps) by default and profiled over 60 steps.
"""

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.compiled.fixtures import large_model  # noqa: E402
from tests.compiled.fixtures.single_catchment import (  # noqa: E402
    RUN_KWARGS,
    build_model,
)
from wsimod.core import constants  # noqa: E402


def load_small():
    return build_model(), RUN_KWARGS


def load_large(path):
    return large_model.load_large_model(path), dict(verbose=False)


def describe(model):
    n_surf = sum(len(n.surfaces) for n in model.nodes_type.get("Land", {}).values())
    return (
        f"{len(model.nodes)} nodes, {len(model.arcs)} arcs, {n_surf} surfaces, "
        f"{len(constants.POLLUTANTS)} pollutants, {len(model.dates)} dates available"
    )


def time_run(model, dates, **kwargs):
    # A fresh model per run: Model.reinit() fails before the first timestep
    # (decay tanks look up temperature at t=None).
    t0 = time.perf_counter()
    model.run(dates=dates, **kwargs)
    return time.perf_counter() - t0


def label(func):
    path, line, name = func
    return f"{Path(path).stem}.{name}" if path != "~" else name


def profile_run(model, dates, kwargs, top=15):
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    model.run(dates=dates, **kwargs)
    prof.disable()
    wall = time.perf_counter() - t0
    st = pstats.Stats(prof, stream=io.StringIO())
    run_key = next(k for k in st.stats if k[2] == "run" and k[0].endswith("model.py"))
    # cProfile's cumulative time for Model.run is unreliable here (it marks
    # the call as recursive), so use the profiled wall-clock time as the total.
    run_total = wall
    run_self = st.stats[run_key][2]

    # Direct callees of Model.run, each with its own total cumulative time.
    # (cProfile marks Model.run as recursive, which zeroes the per-edge times,
    # so per-edge attribution can't be used.) Builtins and dict methods are
    # skipped; the remainder is reported as "other".
    children = {}
    for func, (_, _, _, ct, callers) in st.stats.items():
        if run_key in callers and func != run_key and func[0] != "~":
            children[label(func)] = children.get(label(func), 0) + ct
    dir_key = next(
        (k for k in st.stats if k[2] == "<built-in method builtins.dir>"), None
    )
    if dir_key:
        children["builtins.dir (record_all attribute scan)"] = st.stats[dir_key][3]
    children["Model.run self (loops, recording, mass-balance sums)"] = run_self
    children["other"] = max(run_total - sum(children.values()), 0.0)

    print(f"    profiled run: {run_total:.2f} s for {len(dates)} timesteps")
    print("    Model.run breakdown by direct callee:")
    for name, t in sorted(children.items(), key=lambda x: -x[1])[:14]:
        print(f"      {100 * t / run_total:5.1f}%  {name}")

    print(f"    top {top} by self time:")
    rows = sorted(st.stats.items(), key=lambda kv: -kv[1][2])[:top]
    for func, (cc, nc, tt, ct, _) in rows:
        print(f"      {100 * tt / run_total:5.1f}%  {nc:>10}  {label(func)}")


def bench(name, factory, n_steps, repeat=1, profile_steps=None):
    t0 = time.perf_counter()
    model, kwargs = factory()
    print(f"\n{name}: build/load {time.perf_counter() - t0:.1f} s")
    dates = list(model.dates)[:n_steps]
    print(f"\n== {name}: {describe(model)} ==")
    print(f"    timing {len(dates)} timesteps")
    rec = {k: v for k, v in kwargs.items()}
    rec["record_all"] = True
    norec = dict(verbose=False, record_all=False)
    t_rec = time_run(model, dates, **rec)
    t_norec = np.inf
    for _ in range(repeat):
        model, _ = factory()
        t_norec = min(t_norec, time_run(model, dates, **norec))
    for _ in range(repeat - 1):
        model, _ = factory()
        t_rec = min(t_rec, time_run(model, dates, **rec))
    model, _ = factory()
    print(f"    record_all=True : {t_rec / len(dates) * 1e3:9.2f} ms/step")
    print(f"    record_all=False: {t_norec / len(dates) * 1e3:9.2f} ms/step")
    profile_run(model, dates[:profile_steps], rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-steps", type=int, default=1826)
    ap.add_argument("--large-steps", type=int, default=365)
    ap.add_argument("--large-profile-steps", type=int, default=60)
    ap.add_argument("--skip-large", action="store_true")
    args = ap.parse_args()

    bench("small (single catchment)", load_small, args.small_steps, repeat=3)

    if args.skip_large:
        return
    if not large_model.available():
        print(f"\nskipping large model: {large_model.LARGE_ZIP} not found")
        return
    with large_model.extracted_large_model() as tmp:
        bench(
            "large (model_node_4100)",
            lambda: load_large(tmp),
            args.large_steps,
            profile_steps=args.large_profile_steps,
        )


if __name__ == "__main__":
    main()
