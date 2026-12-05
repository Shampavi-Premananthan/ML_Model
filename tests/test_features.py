import numpy as np
import pandas as pd

from src.features.patient_table import build_patient_table, feature_columns


def _rows(pid, n, outcome, sbp=120):
    return pd.DataFrame({
        "ID": pid, "SBP": [sbp + i for i in range(n)], "DBP": [80] * n, "HR": [70] * n,
        "RR": [18] * n, "BT": [98] * n, "SpO2": [98] * n, "Age": 60, "Gender": 1,
        "GCS": 15, "Na": [np.nan] * (n - 1) + [139.0], "K": 4.0, "Cl": 100.0,
        "Urea": 30.0, "Creatinine": 90.0, "Alcoholic": 1.0, "Smoke": 0.0, "FHCD": 1.0,
        "TriageScore": 2.0, "Outcome": outcome,
    })


def test_one_row_per_patient_and_no_leak_columns():
    df = pd.concat([_rows(1, 8, 1), _rows(2, 3, 0)], ignore_index=True)
    tab = build_patient_table(df, n_first=5)
    assert tab.index.is_unique and len(tab) == 2
    feats = feature_columns(tab)
    assert "Outcome" not in feats and not any("n_rows" in f.lower() for f in feats)


def test_only_first_n_readings_are_used_for_vitals():
    df = _rows(1, 10, 1)
    tab_a = build_patient_table(df, n_first=5)
    df2 = df.copy(); df2.loc[5:, "SBP"] = 999  # change readings AFTER the first five
    tab_b = build_patient_table(df2, n_first=5)
    assert tab_a.loc[1, "SBP"] == tab_b.loc[1, "SBP"] == np.mean([120, 121, 122, 123, 124])


def test_derived_features_formulas():
    tab = build_patient_table(_rows(1, 5, 1), n_first=5)
    sbp, dbp = 122.0, 80.0
    assert tab.loc[1, "PulsePressure"] == sbp - dbp
    assert abs(tab.loc[1, "MAP"] - (dbp + (sbp - dbp) / 3)) < 1e-9
    assert tab.loc[1, "RiskFactorCount"] == 2.0


def test_static_value_taken_from_first_non_missing():
    tab = build_patient_table(_rows(1, 4, 1), n_first=2)
    assert tab.loc[1, "Na"] == 139.0  # present only on the last row, still found


def test_trajectory_features_use_only_first_n_and_fill_short_with_zero():
    from src.features.patient_table import trajectory_features
    df = pd.concat([_rows(1, 10, 1), _rows(2, 2, 0)], ignore_index=True)
    a = trajectory_features(df, n_first=5)
    df2 = df.copy(); df2.loc[(df2.ID == 1) & (df2.index >= 5), "HR"] = 500
    b = trajectory_features(df2, n_first=5)
    pd.testing.assert_frame_equal(a, b)                  # later readings never matter
    assert abs(a.loc[1, "SBP_slope"] - 1.0) < 1e-9                 # SBP rises 1 per reading
    assert a.loc[2, "SBP_slope"] == 0.0                  # <3 points -> 0, not NaN
    assert not a.isna().any().any()


def test_feature_sets_are_nested_sensible():
    from src.features.feature_sets import feature_sets
    from src.features.patient_table import build_full_table
    tab = build_full_table(pd.concat([_rows(1, 8, 1), _rows(2, 6, 0)], ignore_index=True))
    fs = feature_sets(tab)
    assert set(fs["V1 early_mean"]) < set(fs["V2 early_trajectory"])
    assert "Outcome" not in fs["V2 early_trajectory"]
    assert len(fs["V3 paper_informed"]) == 10
