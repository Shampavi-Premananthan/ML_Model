"""Build the one-row-per-patient modelling table.

Intended prediction time: shortly after transfer to the cardiac ward, using
  * patient-level information (age, sex, GCS, labs, lifestyle, family history, triage), and
  * a summary of only the FIRST N vital-sign readings.

Anything that depends on the whole stay (number of readings, later vitals) is excluded
because it would not be known at prediction time and would leak the outcome.

Assumption (documented limitation): for labs/lifestyle/triage we take the first
documented value for the patient. The file does not timestamp them, so a lab value
may in reality have been recorded after the first vital-sign readings.
"""
from __future__ import annotations

import pandas as pd

from src.config import ID_COL, N_FIRST_READINGS, TARGET

STATIC_COLS = ["Age", "Gender", "GCS", "Na", "K", "Cl", "Urea", "Creatinine",
               "Alcoholic", "Smoke", "FHCD", "TriageScore"]
VITAL_COLS = ["SBP", "DBP", "HR", "RR", "BT", "SpO2"]
RISK_FLAGS = ["Alcoholic", "Smoke", "FHCD"]


def add_derived(tab: pd.DataFrame) -> pd.DataFrame:
    """Derived features. Formulas:
    PulsePressure = SBP - DBP
    MAP           = DBP + (SBP - DBP) / 3      (standard mean arterial pressure estimate)
    RiskFactorCount = Alcoholic + Smoke + FHCD  (number of documented risk factors)
    """
    out = tab.copy()
    out["PulsePressure"] = out["SBP"] - out["DBP"]
    out["MAP"] = out["DBP"] + (out["SBP"] - out["DBP"]) / 3
    out["RiskFactorCount"] = out[RISK_FLAGS].sum(axis=1, min_count=1)
    return out


def build_patient_table(clean_df: pd.DataFrame, n_first: int = N_FIRST_READINGS) -> pd.DataFrame:
    """clean_df: output of src.data.load_clean.clean (row order within patient = time order)."""
    grouped = clean_df.groupby(ID_COL, sort=True)
    static = grouped[STATIC_COLS].first()  # first non-missing value per patient
    early = clean_df.groupby(ID_COL, sort=True).head(n_first)
    vitals = early.groupby(ID_COL, sort=True)[VITAL_COLS].mean()
    target = grouped[TARGET].first()
    tab = static.join(vitals).join(target)
    tab = add_derived(tab)
    tab.index.name = ID_COL
    return tab


def feature_columns(tab: pd.DataFrame) -> list[str]:
    return [c for c in tab.columns if c != TARGET]
