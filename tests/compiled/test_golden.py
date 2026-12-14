"""Check the Python reference models still reproduce their golden outputs.

If this fails, the Python model's behaviour has changed. If the change is
intended, regenerate with `python -m tests.compiled.make_golden [--large]`.

The large-model test is local only: it needs tests/compiled/model_node_4100.zip
and its golden outputs, takes several minutes, and runs only with --run-large.
"""

import numpy as np
import pandas as pd
import pytest

from wsimod.core import constants

from tests.compiled.fixtures import large_model
from tests.compiled.make_golden import (
    golden_path,
    load_golden,
    run_reference,
    run_reference_large,
)


@pytest.fixture(autouse=True)
def restore_pollutants():
    yield
    constants.set_default_pollutants()


def assert_frames_match(got_frames, expected_frames):
    for got, expected in zip(got_frames, expected_frames):
        got = got.reset_index(drop=True)
        # Normalise resolution: pandas 3 reads CSV times as datetime64[us],
        # while model runs may produce datetime64[ns].
        got["time"] = pd.to_datetime(got["time"]).astype("datetime64[ns]")
        expected = expected.assign(
            time=pd.to_datetime(expected["time"]).astype("datetime64[ns]")
        )
        assert list(got.columns) == list(expected.columns)
        numeric = got.select_dtypes("number").columns
        np.testing.assert_allclose(
            got[numeric].to_numpy(),
            expected[numeric].to_numpy(),
            rtol=1e-12,
            atol=1e-9,
        )
        other = got.columns.difference(numeric)
        pd.testing.assert_frame_equal(got[other], expected[other])


def test_python_model_matches_golden():
    assert_frames_match(run_reference(), load_golden())


@pytest.mark.large
def test_large_python_model_matches_golden():
    if not large_model.available():
        pytest.skip(f"{large_model.LARGE_ZIP.name} not present (local-only model)")
    if not golden_path("flows", large=True).exists():
        pytest.skip("no local golden outputs: run make_golden --large")
    assert_frames_match(run_reference_large(), load_golden(large=True))
