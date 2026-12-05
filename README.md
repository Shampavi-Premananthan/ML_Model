# CardioGuard SL

Explainable and reliable machine learning on a Sri Lankan cardiac patient dataset
(CM3720 Machine Learning continuous assessment, University of Moratuwa).

> **Academic research prototype. Not a medical device, diagnosis or medical advice.**

## Deliverables

| Item | Location |
|---|---|
| Report (3 pages) | `reports/CardioGuard_SL_Report.docx` and `.pdf` |
| Presentation | `reports/CardioGuard_SL_Presentation.pptx` |
| Web app | `app/streamlit_app.py` |
| EDA diagrams | `reports/figures/eda/` |
| Saved model | `artifacts/model/` |

## Run it

Python 3.11, from this folder:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app uses the saved model and does not need the raw data.

## Reproduce the results

Download the dataset as described in `data/README.md`, save it as
`data/raw/CardiacPatientData.csv`, then run (on Windows, set `PYTHONUTF8=1` first):

```bash
python -m src.data.profile
python -m src.data.eda
python -m src.data.eda_figures
python -m src.models.run_experiments --group baseline
python -m src.models.run_experiments --group advanced
python -m src.models.run_variants
python -m src.evaluation.summarise
python -m src.models.run_tuning --model catboost
python -m src.models.run_tuning --model rf
python -m src.evaluation.calibration
python -m src.evaluation.lab_check
python -m src.models.train_final
python -m src.explainability.explain
python -m src.data.build_published_dataset
python -m pytest
```

## Results in brief

Nested cross-validation, 112 patients (19 deaths), 10 features:

| Model | ROC-AUC (95% CI) | PR-AUC, death |
|---|---|---|
| Random forest | 0.828 (0.73-0.93) | 0.613 |
| CatBoost (saved model) | 0.807 (0.70-0.92) | 0.593 |

The intervals overlap; neither model is shown to be better.

**Data warning:** several blood-test columns have a dominant value that differs by outcome
(Urea is 40 in 12 of 19 deaths and 41 in 29 of 93 survivors). This may be outcome-dependent
filling of missing values in the source. See `reports/lab_check.md`.

## Data and licence

Derived from Rajapaksha et al., *Cardiac Patient Bed Head Ticket Dataset*,
https://doi.org/10.5281/zenodo.7603772, CC BY 4.0. Details in `data/README.md`.
