"""Regenerate the golden outputs of the compiled-backend reference models.

The golden files are the Python reference results that the compiled backend
is tested against. Regenerate them only when the Python model's behaviour is
intentionally changed:

    python -m tests.compiled.make_golden            # small model (tracked)
    python -m tests.compiled.make_golden --large    # large model (local only)

The large model needs tests/compiled/model_node_4100.zip. Its golden outputs
(one year) are written to tests/compiled/golden/local/, which is not tracked.
"""

import argparse
from pathlib import Path

import pandas as pd

from tests.compiled.fixtures import large_model
from tests.compiled.fixtures.single_catchment import RUN_KWARGS, build_model

GOLDEN_DIR = Path(__file__).parent / "golden"
NAMES = ("flows", "tanks", "surfaces")


def run_reference():
    """Run the small Python model and return (flows, tanks, surfaces)."""
    model = build_model()
    flows, tanks, _, surfaces = model.run(**RUN_KWARGS)
    return tuple(pd.DataFrame(x) for x in (flows, tanks, surfaces))


def run_reference_large():
    """Run one year of the large Python model and return (flows, tanks)."""
    with large_model.extracted_large_model() as path:
        model = large_model.load_large_model(path)
        dates = model.dates[: large_model.N_STEPS]
        flows, tanks, _, _ = model.run(dates=dates, **large_model.RUN_KWARGS)
    return pd.DataFrame(flows), pd.DataFrame(tanks)


def golden_path(name, large=False):
    if large:
        return GOLDEN_DIR / "local" / f"model_node_4100_{name}.csv.gz"
    return GOLDEN_DIR / f"single_catchment_{name}.csv.gz"


def load_golden(large=False):
    """Load golden DataFrames: (flows, tanks, surfaces), or (flows, tanks) if large."""
    names = NAMES[:2] if large else NAMES
    return tuple(
        pd.read_csv(golden_path(name, large), parse_dates=["time"]) for name in names
    )


def write(frames, large):
    names = NAMES[:2] if large else NAMES
    for name, df in zip(names, frames):
        path = golden_path(name, large)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format="%.17g")
        print(f"wrote {path} ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true", help="large model (local only)")
    args = ap.parse_args()
    if args.large:
        if not large_model.available():
            raise SystemExit(f"{large_model.LARGE_ZIP} not found")
        write(run_reference_large(), large=True)
    else:
        write(run_reference(), large=False)


if __name__ == "__main__":
    main()
