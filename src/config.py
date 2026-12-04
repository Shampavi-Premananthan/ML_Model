"""Central configuration so every script uses the same paths and seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "CardiacPatientData.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

SEED = 42
TARGET = "Outcome"
ID_COL = "ID"

# Number of earliest vital-sign readings used per patient. Fixed in advance
# (a design decision about "early" prediction), NOT tuned against the outcome.
N_FIRST_READINGS = 5
EXPECTED_MD5 = "dabe240253bfd8c3dcc1df95176bcf58"
