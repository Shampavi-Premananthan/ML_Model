import numpy as np
import pandas as pd
import pytest

from src.config import ID_COL, RAW_CSV, TARGET
from src.data.load_clean import PLAUSIBLE_RANGES, clean, load_raw

needs_data = pytest.mark.skipif(not RAW_CSV.exists(), reason="raw CSV not downloaded")


@needs_data
def test_raw_loads_with_expected_shape():
    df = load_raw()
    assert df.shape == (5906, 20)
    assert df[ID_COL].nunique() == 112


@needs_data
def test_outcome_is_constant_within_patient():
    df = load_raw()
    assert (df.groupby(ID_COL)[TARGET].nunique() == 1).all()


def test_clean_blanks_impossible_values_and_keeps_valid():
    df = pd.DataFrame({
        "ID": [1, 1, 1], "SBP": [120, 5, 130], "DBP": [80, 999, 90], "HR": [70, 6, 75],
        "RR": [18, 100, 20], "BT": [98, 98, 98], "SpO2": [98, 15, 97],
        "GCS": [15, 100, 14], "Ceratinine": [90.0, 91.0, np.nan], "Outcome": [1, 1, 1],
    })
    out, log = clean(df)
    assert "Creatinine" in out.columns
    assert out.loc[1, ["SBP", "DBP", "HR", "RR", "SpO2", "GCS"]].isna().all()
    assert out.loc[0, "SBP"] == 120 and out.loc[2, "GCS"] == 14
    assert df.loc[1, "DBP"] == 999  # original frame untouched
    assert set(PLAUSIBLE_RANGES) <= set(log)


def test_clean_does_not_use_outcome():
    df = pd.DataFrame({"ID": [1], "SBP": [120], "DBP": [80], "HR": [70], "RR": [18],
                       "BT": [98], "SpO2": [98], "GCS": [15], "Outcome": [0]})
    a, _ = clean(df)
    b, _ = clean(df.assign(Outcome=1))
    pd.testing.assert_frame_equal(a.drop(columns="Outcome"), b.drop(columns="Outcome"))
