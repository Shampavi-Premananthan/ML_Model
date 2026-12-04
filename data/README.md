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

## Things not yet confirmed

- The record page does not define what `Outcome = 0` and `Outcome = 1` mean. The authors
  have been contacted; until they answer, this project refers to the label only as
  "Outcome as coded in the source dataset".
- The record page contains no ethics statement. Whether a derived copy of the data may be
  re-published has been queried with the authors, so this repository does not include
  the data files.

## What was found in the file (reproducible with `python -m src.data.profile`)

See `reports/data_profile.md` once generated.
