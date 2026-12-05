"""CardioGuard SL web app.

Run from the project root:  streamlit run app/streamlit_app.py
Uses only the saved model and saved aggregate results; the raw dataset is not needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier, Pool

from src.config import ARTIFACT_DIR, REPORT_DIR

FIG = REPORT_DIR / "figures"
DISCLAIMER = ("**Academic research prototype. Not a medical device, diagnosis or medical advice.** "
              "Built from 112 patients (19 deaths) at one hospital.")

# feature -> (label, input step). Units are not stated in the source dataset.
FIELDS = {
    "Age": ("Age (years)", 1.0),
    "HR": ("Heart rate (mean of first 5 readings)", 1.0),
    "RR": ("Respiratory rate (mean of first 5 readings)", 1.0),
    "SBP": ("Systolic BP (mean of first 5 readings)", 1.0),
    "SpO2": ("SpO2 (mean of first 5 readings)", 0.5),
    "Creatinine": ("Creatinine", 1.0),
    "Urea": ("Urea", 1.0),
    "Na": ("Sodium (Na)", 0.5),
    "K": ("Potassium (K)", 0.1),
}
VITALS = ["Age", "HR", "RR", "SBP", "SpO2"]
LABS = ["Creatinine", "Urea", "Na", "K"]


@st.cache_resource
def load_model():
    meta = json.loads((ARTIFACT_DIR / "model" / "model_meta.json").read_text(encoding="utf-8"))
    model = CatBoostClassifier().load_model(str(ARTIFACT_DIR / "model" / "catboost_v3.cbm"))
    return model, meta


def predict(model, meta, values: dict) -> tuple[float, pd.Series]:
    """Return (probability of death, per-feature SHAP contribution toward death in log-odds)."""
    row = pd.DataFrame([values])[meta["features"]].astype(float)
    p_death = float(model.predict_proba(row)[0, list(model.classes_).index(0)])
    shap = model.get_feature_importance(Pool(row), type="ShapValues")[0][:-1]
    return p_death, pd.Series(-shap, index=meta["features"])  # model's positive class is survival


def number_field(name: str, meta: dict, column) -> float:
    label, step = FIELDS[name]
    lo, hi = meta["training_ranges"][name]
    value = column.number_input(label, min_value=0.0, max_value=1000.0,
                                value=float(meta["training_medians"][name]), step=step,
                                help=f"Range seen in training: {lo:g} to {hi:g}")
    if not lo <= value <= hi:
        column.warning(f"Outside the training range ({lo:g} to {hi:g}); the estimate is unreliable.")
    return value


def predict_tab() -> None:
    model, meta = load_model()
    st.caption("Starting values are the training medians. Units are not stated in the source dataset.")
    left, right = st.columns(2)
    left.subheader("Age and vital signs")
    right.subheader("Blood tests and history")
    values = {name: number_field(name, meta, left) for name in VITALS}
    right.caption("Caution: blood-test values in the source data show a suspicious pattern by "
                  "outcome (see Model results). Their effect on the estimate may be an artefact.")
    no_labs = right.checkbox("Blood tests not available")
    for name in LABS:
        values[name] = np.nan if no_labs else number_field(name, meta, right)
    fhcd = right.selectbox("Family history of ischemic heart disease (FHCD)",
                           ["Not recorded", "0", "1"], index=1,
                           help="Coded 0/1 in the source; the coding is not documented.")
    values["FHCD"] = np.nan if fhcd == "Not recorded" else float(fhcd)

    p_death, contrib = predict(model, meta, values)
    base_rate = meta["n_deaths"] / meta["n_patients"]

    st.divider()
    a, b = st.columns(2)
    a.metric("Estimated probability of hospital death", f"{p_death:.1%}")
    b.metric("Death rate in the training data", f"{base_rate:.1%}")
    st.progress(min(max(p_death, 0.0), 1.0))
    if p_death >= base_rate:
        st.warning("Above the average risk in this dataset.")
    else:
        st.info("Below the average risk in this dataset. This does not mean the patient is safe.")

    st.subheader("What moved this estimate")
    c = contrib.reindex(contrib.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(c.index, c.values, color=["#c0392b" if v > 0 else "#2471a3" for v in c.values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (log-odds): left lowers risk of death, right raises it")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("SHAP shows what the model uses. It is not evidence of cause and effect.")


def eda_tab() -> None:
    figs = sorted((FIG / "eda").glob("*.png"))
    if not figs:
        st.info("No EDA figures yet. Run `python -m src.data.eda_figures`.")
    for f in figs:
        st.subheader(f.stem.split("_", 1)[1].replace("_", " ").capitalize())
        st.image(str(f))


def results_tab() -> None:
    for name in ("results_summary.md", "feature_set_comparison.md", "lab_check.md"):
        path = REPORT_DIR / name
        if path.exists():
            raw = path.read_bytes()
            try:
                st.markdown(raw.decode("utf-8"))
            except UnicodeDecodeError:  # written on Windows without PYTHONUTF8
                st.markdown(raw.decode("cp1252"))
    for title, name in [("Calibration", "calibration_curve.png"),
                        ("SHAP summary (final model)", "shap_summary.png"),
                        ("Permutation importance (held-out folds)", "permutation_importance.png")]:
        if (FIG / name).exists():
            st.subheader(title)
            st.image(str(FIG / name))


def about_tab() -> None:
    st.markdown("""
**Data.** Rajapaksha, L.; Vidanagamachchi, S.; Gunawardena, S.; Thambawita, V.
*Cardiac Patient Bed Head Ticket Dataset.* Zenodo, https://doi.org/10.5281/zenodo.7603772,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This app uses a model trained on a
cleaned, patient-level version of that data.

**Model.** CatBoost on 10 features chosen from the source paper before evaluation.
Performance is reported from nested cross-validation, not from the saved model.

**Limits.** Small single-hospital sample, undocumented units and coding, unknown timing of
death relative to the readings, and no external validation.
""")


def main() -> None:
    st.set_page_config(page_title="CardioGuard SL", page_icon="🫀", layout="wide")
    st.title("CardioGuard SL")
    st.write("Explainable estimate of hospital outcome for cardiac ward patients, Sri Lanka.")
    st.error(DISCLAIMER)
    for tab, render in zip(st.tabs(["Risk estimate", "Data exploration", "Model results", "About"]),
                           [predict_tab, eda_tab, results_tab, about_tab]):
        with tab:
            render()


main()
