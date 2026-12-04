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

## Redistribution

The licence (CC BY 4.0) permits sharing adapted material with attribution and a note that
changes were made. The repository still does not store the raw rows; a derived dataset
(with this attribution and a list of every transformation) is published separately.
The authors were also contacted as a courtesy.

## What was found in the file (reproducible with `python -m src.data.profile`)

See `reports/data_profile.md` once generated.
