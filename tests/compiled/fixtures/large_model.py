"""Large reference model (local only, not tracked in git).

`tests/compiled/model_node_4100.zip`: 1,427 nodes, 3,280 arcs, 2,598 surfaces
(Growing, Garden, Impervious), 12 pollutants. Place the zip there to enable
the large-model benchmark and golden test; everything skips without it.

Usage:
    with extracted_large_model() as path:
        model = load_large_model(path)
        model.run(dates=model.dates[:N_STEPS], **RUN_KWARGS)
"""

import contextlib
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from wsimod.orchestration.model import Model

LARGE_ZIP = Path(__file__).resolve().parents[1] / "model_node_4100.zip"
N_STEPS = 365  # one year is enough: cost per timestep is roughly constant
RUN_KWARGS = dict(verbose=False, record_all=True)


def available():
    return LARGE_ZIP.exists()


@contextlib.contextmanager
def extracted_large_model():
    """Extract the zip to a temporary directory and yield its path."""
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(LARGE_ZIP) as z:
            z.extractall(tmp)
        yield Path(tmp)


def load_large_model(path):
    """Load the model from an extracted directory.

    The config has no `dates`, and `Model.load` with a unified data file
    doesn't derive them, so they are taken from the parquet data (daily).
    """
    model = Model()
    model.load(str(path))
    if not hasattr(model, "dates"):
        times = pd.read_parquet(Path(path) / "unified_data.parquet", columns=["time"])
        model.dates = sorted(pd.to_datetime(times["time"].unique()))
    return model
