"""Load the raw CSV and clean data-entry errors without touching the file on disk.

Cleaning rule: a value outside a *physiological plausibility range* is treated as a
data-entry error and set to missing (NaN). These ranges are deliberately wide: they
only catch impossible values (e.g. DBP = 999, GCS = 100). They are NOT clinical
risk thresholds. The Outcome column is never used here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EXPECTED_MD5, RAW_CSV

# column -> (lowest plausible, highest plausible), inclusive
PLAUSIBLE_RANGES = {
    "SBP": (50, 300),
    "DBP": (20, 200),
    "HR": (20, 250),
    "RR": (4, 60),
    "BT": (90, 110),   # degrees Fahrenheit in this file (values 94-100)
    "SpO2": (50, 100),
    "GCS": (3, 15),    # Glasgow Coma Scale is defined from 3 to 15
}

RENAME = {"Ceratinine": "Creatinine"}  # source file has a spelling error


def md5_of(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_raw(path: Path = RAW_CSV, check_hash: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset as described in data/README.md."
        )
    if check_hash and md5_of(path) != EXPECTED_MD5:
        raise ValueError("MD5 of the CSV does not match the published file.")
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy and a log of how many values were blanked per column."""
    out = df.rename(columns=RENAME).copy()
    log: dict[str, int] = {}
    for col, (lo, hi) in PLAUSIBLE_RANGES.items():
        bad = out[col].notna() & ~out[col].between(lo, hi)
        log[col] = int(bad.sum())
        out.loc[bad, col] = np.nan
    # Diastolic must be below systolic; blank both if not (cannot tell which is wrong).
    inverted = out["DBP"].notna() & out["SBP"].notna() & (out["DBP"] >= out["SBP"])
    log["SBP_DBP_inverted_rows"] = int(inverted.sum())
    out.loc[inverted, ["SBP", "DBP"]] = np.nan
    return out, log
