"""Pre-specified feature sets, declared BEFORE looking at any result.

V1 early_mean        - static info + mean of first 5 vitals + derived (21 features)
V2 early_trajectory  - V1 + slope and SD of HR, RR, SBP, SpO2 over the first 5 readings
V3 paper_informed    - compact set of features that the source paper reports as the key
                       predictors (creatinine, sodium, urea, potassium, family history, age)
                       plus the core vital signs. Chosen from the literature, not from
                       this dataset's outcomes. Few features suit only 19 events.
"""
from __future__ import annotations

from src.config import TARGET
from src.features.patient_table import TRAJ_VITALS

PAPER_INFORMED = ["Age", "Creatinine", "Na", "Urea", "K", "FHCD", "HR", "RR", "SBP", "SpO2"]


def feature_sets(full_table) -> dict[str, list[str]]:
    all_cols = [c for c in full_table.columns if c != TARGET]
    traj = [c for c in all_cols if any(c.startswith(v + "_") and c.endswith(("_slope", "_std"))
                                       for v in TRAJ_VITALS)]
    early_mean = [c for c in all_cols if c not in traj]
    return {
        "V1 early_mean": early_mean,
        "V2 early_trajectory": early_mean + traj,
        "V3 paper_informed": PAPER_INFORMED,
    }
