# Data source and attribution

## Original dataset (not redistributed in this repository)

- **Title:** Cardiac Patient Bed Head Ticket Dataset
- **Authors:** Lahiru Rajapaksha, Sugandima Vidanagamachchi, Vajira Thambawita, Sampath Gunawardena
- **Publisher / DOI:** Zenodo, https://doi.org/10.5281/zenodo.7603772
- **Record:** https://zenodo.org/records/7603772
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Collection context (per the record):** data manually extracted from Bed Head Tickets of
  patients transferred from the Emergency Treatment Unit to the cardiac ward at
  Teaching Hospital Karapitiya, Galle, Sri Lanka.
- **File used:** `CardiacPatientData.csv` (MD5 `dabe240253bfd8c3dcc1df95176bcf58`)

This project is a **derived analysis** of that dataset. It is not an independently
collected dataset, and the original authors retain credit for the data.

## How to obtain it

1. Download the file from the Zenodo record above.
2. Check the MD5 hash matches the value above.
3. Save it as `data/raw/CardiacPatientData.csv` (this path is git-ignored).
4. Never edit the file in place; all cleaning happens in code and writes to `data/processed/`.

## Source paper (cite this in the report)

Rajapaksha, L.T.W.; Vidanagamachchi, S.M.; Gunawardena, S.; Thambawita, V. *An Open-Access
Dataset of Hospitalized Cardiac-Arrest Patients: Machine-Learning-Based Predictions Using
Clinical Documentation.* Biomedinformatics 2024, 4, 34-49. https://doi.org/10.3390/biomedinformatics4010003
(open access, CC BY 4.0).

Facts taken from that paper (not from the CSV):

- **Outcome coding:** the paper's model figure gives the class label as **Death = 0,
  Survive = 1**. So `Outcome = 0` (19 patients) is hospital death and is the clinically
  adverse class; `Outcome = 1` (93 patients) is survival.
- **Ethics:** approved by the Ethics Review Committee, Faculty of Medicine, University of
  Ruhuna (protocol 2019/P/063, approved 27 November 2019); data access permitted by the
  Director of Teaching Hospital Karapitiya; retrospective study, consent not applicable.
- **Study period:** 13 August 2018 - 6 February 2020; 112 patients aged 15-89;
  the paper's own limitations: small sample, single hospital unit, manual extraction.
- The authors themselves released the data openly on Zenodo under CC BY 4.0.

## Redistribution - confirmed by the authors

On 5 December 2026 the first author (Lahiru Rajapaksha, copied to the co-authors) confirmed
by email:

- `Outcome`: **1 = survived (93 patients), 0 = died (19 patients)** - the patient's hospital
  outcome, not a cardiac-arrest event as such.
- CC BY 4.0 permits adapting, cleaning and republishing a processed version (for example
  on Kaggle), provided that we: (1) cite both the Zenodo dataset (DOI 10.5281/zenodo.7603772)
  and the paper (BioMedInformatics 2024, 4(1), 3; DOI 10.3390/biomedinformatics4010003),
  (2) link the licence (https://creativecommons.org/licenses/by/4.0/),
  (3) clearly document every modification, and (4) add no further legal or technical
  restrictions.

The derived CSVs are kept locally under `data/published/` and are excluded from Git; the data
card is tracked separately. The raw source file is also not stored in this repository.

## What was found in the file (reproducible with `python -m src.data.profile`)

See `reports/data_profile.md` once generated.
