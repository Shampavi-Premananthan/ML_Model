"""Build the derived (published) dataset files and the data card from the raw CSV.

Outputs in data/published/:
  cardioguard_sl_cleaned_readings.csv  - every row of the source, cleaned (5,906 rows)
  cardioguard_sl_patient_features.csv  - one row per patient with engineered features (112 rows)
  README.md                            - the data card (Hugging Face / Kaggle compatible)
"""
from __future__ import annotations

import pandas as pd

from src.config import ID_COL, N_FIRST_READINGS, ROOT, TARGET
from src.data.load_clean import clean, load_raw
from src.features.patient_table import build_full_table

OUT = ROOT / "data" / "published"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    cleaned, log = clean(raw)
    pat = build_full_table(cleaned)
    cleaned.to_csv(OUT / "cardioguard_sl_cleaned_readings.csv", index=False)
    pat.round(4).to_csv(OUT / "cardioguard_sl_patient_features.csv")

    n_rows, n_pat = len(raw), raw[ID_COL].nunique()
    per = cleaned.groupby(ID_COL).agg(g=("Gender", "first"), o=(TARGET, "first"))
    n_g1 = int((per.g == 1).sum()); n_g0 = int((per.g == 0).sum())
    n_dead, n_surv = int((per.o == 0).sum()), int((per.o == 1).sum())
    miss = cleaned.drop(columns=[ID_COL, TARGET]).isna().mean().mul(100).round(1)
    lab_miss = f"{miss['Na']:.0f}-{miss['Urea']:.0f}%"
    dup = int(raw.duplicated().sum())

    card = f"""---
license: cc-by-4.0
pretty_name: CardioGuard SL - derived cardiac patient dataset (Sri Lanka)
size_categories:
  - 1K<n<10K
task_categories:
  - tabular-classification
tags:
  - medical
  - sri-lanka
  - cardiac
---

# CardioGuard SL - derived cardiac patient dataset

**This is a derived (adapted) dataset. It is NOT an independently collected dataset and it
is not endorsed by the original authors.** All clinical data come from the dataset below;
the original authors keep credit for collecting them.

## Source and attribution (CC BY 4.0)

- **Original dataset:** Rajapaksha, L.; Vidanagamachchi, S.; Gunawardena, S.; Thambawita, V.
  (2023). *Cardiac Patient Bed Head Ticket Dataset.* Zenodo.
  https://doi.org/10.5281/zenodo.7603772 (record: https://zenodo.org/records/7603772)
- **Accompanying paper:** Rajapaksha, L.T.W.; Vidanagamachchi, S.M.; Gunawardena, S.;
  Thambawita, V. *An Open-Access Dataset of Hospitalized Cardiac-Arrest Patients:
  Machine-Learning-Based Predictions Using Clinical Documentation.* BioMedInformatics 2024,
  4(1), 34-49. https://doi.org/10.3390/biomedinformatics4010003
- **Licence of the original and of this derived dataset:** Creative Commons Attribution 4.0
  International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ . No additional
  restrictions are applied. The original authors confirmed by email (5 Dec 2026) that
  adapting and republishing a processed version under these terms is permitted.
- **Context (from the paper):** records manually extracted from Bed Head Tickets of
  patients transferred from the Emergency Treatment Unit to the cardiac ward, Teaching
  Hospital Karapitiya, Galle, Sri Lanka (13 Aug 2018 - 6 Feb 2020). The paper reports ethics
  approval from the Faculty of Medicine, University of Ruhuna (protocol 2019/P/063).
- **Derived by:** the CardioGuard SL project (University of Moratuwa, CM3720 coursework).
  Code: see the project repository.

## Files

| File | Rows | Description |
|---|---|---|
| `cardioguard_sl_cleaned_readings.csv` | {n_rows} | Every row of the source, with impossible values blanked (see below). One row per patient observation. |
| `cardioguard_sl_patient_features.csv` | {n_pat} | One row per patient: static information, summaries of the first {N_FIRST_READINGS} readings, derived features, and the target. |

**Records:** {n_rows} observation rows from **{n_pat} unique patients** (`ID` 1-{n_pat}; sequential
numbers from the source, no names or other direct identifiers). Rows per patient: median
{int(raw.groupby(ID_COL).size().median())}, min {int(raw.groupby(ID_COL).size().min())}, max {int(raw.groupby(ID_COL).size().max())}.
**No synthetic rows were added and no rows were duplicated.**

## Target

`Outcome` - the patient's **hospital outcome** (confirmed by the authors):
**1 = survived ({n_surv} patients), 0 = died ({n_dead} patients)**. It is constant within a patient
and is repeated on every row in the readings file. Class balance is therefore {n_surv}:{n_dead}
(about 83% survived), so accuracy alone is misleading.

## Columns - `cardioguard_sl_cleaned_readings.csv`

Units are **not stated in the source**; the notes show only what the values look like.

| Column | Meaning | Notes |
|---|---|---|
| ID | Patient number | 1-{n_pat}; rows of one patient are contiguous and in time order |
| SBP, DBP | Systolic / diastolic blood pressure | blanked if outside 50-300 / 20-200, or if DBP >= SBP |
| HR | Heart rate | blanked if outside 20-250 |
| RR | Respiratory rate | blanked if outside 4-60 |
| BT | Body temperature | values 94-100 (unit not stated) |
| SpO2 | Oxygen saturation | blanked if outside 50-100 |
| Age | Age in years | 15-89 |
| Gender | 0 / 1 | coding not documented; {n_g1} patients have 1 and {n_g0} have 0 (the paper reports 82 male / 30 female in the text and 80 / 32 in a figure) |
| GCS | Glasgow Coma Scale | blanked if outside 3-15 |
| Na, K, Cl, Urea, Creatinine | Serum electrolytes and kidney markers | `Ceratinine` in the source was renamed `Creatinine`; {lab_miss} missing at row level |
| Alcoholic, Smoke | Alcohol use, smoking | 0/1, coding not documented; missing in about 30% of rows |
| FHCD | Family history of ischemic heart disease | 0/1, coding not documented |
| TriageScore | Triage risk score on admission | values 1-3 |
| Outcome | see Target | |

## Columns - `cardioguard_sl_patient_features.csv`

- Patient-level values (`Age`, `Gender`, `GCS`, `Na`, `K`, `Cl`, `Urea`, `Creatinine`, `Alcoholic`,
  `Smoke`, `FHCD`, `TriageScore`): the **first documented (non-missing) value** for that patient.
  The source has no timestamps for these, so a value may in reality have been recorded later.
- `SBP`, `DBP`, `HR`, `RR`, `BT`, `SpO2`: **mean of the first {N_FIRST_READINGS} readings**.
- `PulsePressure` = SBP - DBP; `MAP` = DBP + (SBP - DBP) / 3 (both from the means);
  `RiskFactorCount` = Alcoholic + Smoke + FHCD.
- `HR_slope`, `RR_slope`, `SBP_slope`, `SpO2_slope`: least-squares slope per reading over the
  first {N_FIRST_READINGS} readings (0 if fewer than 3 valid points); `*_std`: standard deviation
  over the same readings (0 if fewer than 2).
- `Outcome`: target.
- Only the first {N_FIRST_READINGS} readings are used on purpose. Whole-stay quantities (such as the
  number of readings) would not be known at prediction time and are excluded; longer windows can
  encode length of stay, which differs between outcomes.

## Every modification made to the source file

1. Renamed column `Ceratinine` to `Creatinine`.
2. Set to missing (empty) the values that are physiologically impossible (data-entry errors):
   SBP {log['SBP']}, DBP {log['DBP']}, HR {log['HR']}, RR {log['RR']}, BT {log['BT']}, SpO2 {log['SpO2']},
   GCS {log['GCS']} values; plus {log['SBP_DBP_inverted_rows']} rows where DBP >= SBP had both blood pressures
   set to missing. These ranges only catch impossible values; they are not clinical thresholds.
3. No other values were changed, no rows removed ({dup} exact duplicate rows were kept because they may
   be genuine repeated readings), and no missing values were imputed in the readings file.
4. Built the patient-level feature file as described above; its numeric values are rounded to 4 decimal places.

## Limitations

- Very small: {n_pat} patients, only **{n_dead} deaths**. Any model estimate has wide uncertainty.
- Single hospital unit, retrospective, manually extracted from paper records (limitations also
  stated by the original authors). May not generalise to other hospitals or populations.
- Coding and units of several columns are not documented (see tables). The time spacing of readings
  is described in the paper as hourly but is not stored in the file.
- Laboratory columns are about {lab_miss} missing at row level; they are mostly constant per patient.
- Time of death relative to the readings is unknown, so models trained here estimate risk from early
  readings but are **not** a validated early-warning system.
- Several blood-test columns have a dominant value that differs by outcome (for example
  Urea 40 in 12 of 19 deaths, 41 in 29 of 93 survivors). This may reflect outcome-dependent
  filling of missing values in the source; it is not confirmed. Use these columns with caution.
- Research use only. Not for clinical decision-making.
"""
    (OUT / "README.md").write_text(card)
    print("rows", n_rows, "patients", n_pat, "Gender=1/0:", n_g1, n_g0, "deaths", n_dead)
    print(pat.shape, "->", sorted(OUT.iterdir()))


if __name__ == "__main__":
    main()
