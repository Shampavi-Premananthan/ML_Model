import pandas as pd
import pytest

from src.config import ROOT

PUB = ROOT / "data" / "published"
needs = pytest.mark.skipif(not (PUB / "README.md").exists(), reason="published dataset not built")


@needs
def test_published_readings_counts_and_no_impossible_values():
    d = pd.read_csv(PUB / "cardioguard_sl_cleaned_readings.csv")
    assert len(d) == 5906 and d.ID.nunique() == 112 and "Creatinine" in d and "Ceratinine" not in d
    assert d.GCS.dropna().between(3, 15).all() and d.DBP.dropna().max() <= 200
    assert (d.groupby("ID").Outcome.nunique() == 1).all()


@needs
def test_published_patient_table_matches_outcome_counts():
    p = pd.read_csv(PUB / "cardioguard_sl_patient_features.csv")
    assert len(p) == 112 and p.ID.is_unique
    assert p.Outcome.value_counts().to_dict() == {1: 93, 0: 19}
    assert not any("n_rows" in c.lower() for c in p.columns)


@needs
def test_data_card_has_required_sections_and_attribution():
    t = (PUB / "README.md").read_text()
    for must in ["10.5281/zenodo.7603772", "10.3390/biomedinformatics4010003",
                 "creativecommons.org/licenses/by/4.0", "Every modification", "Limitations",
                 "unique patients", "## Target", "NOT an independently collected"]:
        assert must in t, must
