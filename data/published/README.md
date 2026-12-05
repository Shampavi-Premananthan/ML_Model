---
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

The CSV files described below are kept locally and excluded from this Git repository snapshot.
This card documents the derived files supplied separately; the row-level records are not committed.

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
| `cardioguard_sl_cleaned_readings.csv` | 5906 | Every row of the source, with impossible values blanked (see below). One row per patient observation. |
| `cardioguard_sl_patient_features.csv` | 112 | One row per patient: static information, summaries of the first 5 readings, derived features, and the target. |

**Records:** 5906 observation rows from **112 unique patients** (`ID` 1-112; sequential
numbers from the source, no names or other direct identifiers). Rows per patient: median
49, min 1, max 266.
**No synthetic rows were added and no rows were duplicated.**

## Target

`Outcome` - the patient's **hospital outcome** (confirmed by the authors):
**1 = survived (93 patients), 0 = died (19 patients)**. It is constant within a patient
and is repeated on every row in the readings file. Class balance is therefore 93:19
(about 83% survived), so accuracy alone is misleading.

## Columns - `cardioguard_sl_cleaned_readings.csv`

Units are **not stated in the source**; the notes show only what the values look like.

| Column | Meaning | Notes |
|---|---|---|
| ID | Patient number | 1-112; rows of one patient are contiguous and in time order |
| SBP, DBP | Systolic / diastolic blood pressure | blanked if outside 50-300 / 20-200, or if DBP >= SBP |
| HR | Heart rate | blanked if outside 20-250 |
| RR | Respiratory rate | blanked if outside 4-60 |
| BT | Body temperature | values 94-100 (unit not stated) |
| SpO2 | Oxygen saturation | blanked if outside 50-100 |
| Age | Age in years | 15-89 |
| Gender | 0 / 1 | coding not documented; 82 patients have 1 and 30 have 0 (the paper reports 82 male / 30 female in the text and 80 / 32 in a figure) |
| GCS | Glasgow Coma Scale | blanked if outside 3-15 |
| Na, K, Cl, Urea, Creatinine | Serum electrolytes and kidney markers | `Ceratinine` in the source was renamed `Creatinine`; 55-56% missing at row level |
| Alcoholic, Smoke | Alcohol use, smoking | 0/1, coding not documented; missing in about 30% of rows |
| FHCD | Family history of ischemic heart disease | 0/1, coding not documented |
| TriageScore | Triage risk score on admission | values 1-3 |
| Outcome | see Target | |

## Columns - `cardioguard_sl_patient_features.csv`

- Patient-level values (`Age`, `Gender`, `GCS`, `Na`, `K`, `Cl`, `Urea`, `Creatinine`, `Alcoholic`,
  `Smoke`, `FHCD`, `TriageScore`): the **first documented (non-missing) value** for that patient.
  The source has no timestamps for these, so a value may in reality have been recorded later.
- `SBP`, `DBP`, `HR`, `RR`, `BT`, `SpO2`: **mean of the first 5 readings**.
- `PulsePressure` = SBP - DBP; `MAP` = DBP + (SBP - DBP) / 3 (both from the means);
  `RiskFactorCount` = Alcoholic + Smoke + FHCD.
- `HR_slope`, `RR_slope`, `SBP_slope`, `SpO2_slope`: least-squares slope per reading over the
  first 5 readings (0 if fewer than 3 valid points); `*_std`: standard deviation
  over the same readings (0 if fewer than 2).
- `Outcome`: target.
- Only the first 5 readings are used on purpose. Whole-stay quantities (such as the
  number of readings) would not be known at prediction time and are excluded; longer windows can
  encode length of stay, which differs between outcomes.

## Every modification made to the source file

1. Renamed column `Ceratinine` to `Creatinine`.
2. Set to missing (empty) the values that are physiologically impossible (data-entry errors):
   SBP 8, DBP 14, HR 14, RR 14, BT 0, SpO2 10,
   GCS 48 values; plus 6 rows where DBP >= SBP had both blood pressures
   set to missing. These ranges only catch impossible values; they are not clinical thresholds.
3. No other values were changed, no rows removed (54 exact duplicate rows were kept because they may
   be genuine repeated readings), and no missing values were imputed in the readings file.
4. Built the patient-level feature file as described above; its numeric values are rounded to 4 decimal places.

## Limitations

- Very small: 112 patients, only **19 deaths**. Any model estimate has wide uncertainty.
- Single hospital unit, retrospective, manually extracted from paper records (limitations also
  stated by the original authors). May not generalise to other hospitals or populations.
- Coding and units of several columns are not documented (see tables). The time spacing of readings
  is described in the paper as hourly but is not stored in the file.
- Laboratory columns are about 55-56% missing at row level; they are mostly constant per patient.
- Time of death relative to the readings is unknown, so models trained here estimate risk from early
  readings but are **not** a validated early-warning system.
- Several blood-test columns have a dominant value that differs by outcome (for example
  Urea 40 in 12 of 19 deaths, 41 in 29 of 93 survivors). This may reflect outcome-dependent
  filling of missing values in the source; it is not confirmed. Use these columns with caution.
- Research use only. Not for clinical decision-making.
