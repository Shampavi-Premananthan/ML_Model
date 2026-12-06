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
RADAR_FEATURES = ("Age", "HR", "RR", "SBP", "SpO2", "Creatinine")
OUTCOME_MEDIANS = {
    "Survived (n=93)": {
        "Age": 61.0, "HR": 75.4, "RR": 19.8, "SBP": 130.4, "SpO2": 98.0, "Creatinine": 91.0,
    },
    "Died (n=19)": {
        "Age": 72.0, "HR": 95.8, "RR": 22.4, "SBP": 119.2, "SpO2": 98.0, "Creatinine": 98.0,
    },
}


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


def initialize_inputs(meta: dict) -> None:
    for name, median in meta["training_medians"].items():
        key = f"input_{name}"
        if key not in st.session_state:
            st.session_state[key] = "Yes" if name == "FHCD" and median >= 0.5 else (
                "No" if name == "FHCD" else float(median)
            )
    st.session_state.setdefault("blood_tests_unavailable", False)


def reset_to_medians(meta: dict) -> None:
    for name, median in meta["training_medians"].items():
        key = f"input_{name}"
        st.session_state[key] = "Yes" if name == "FHCD" and median >= 0.5 else (
            "No" if name == "FHCD" else float(median)
        )
    st.session_state["blood_tests_unavailable"] = False


def reset_feature_to_median(name: str, meta: dict) -> None:
    median = meta["training_medians"][name]
    st.session_state[f"input_{name}"] = (
        "Yes" if name == "FHCD" and median >= 0.5 else (
            "No" if name == "FHCD" else float(median)
        )
    )


def radar_figure(values: dict, meta: dict):
    angles = np.linspace(0, 2 * np.pi, len(RADAR_FEATURES), endpoint=False)
    closed_angles = np.append(angles, angles[0])

    def normalize(name: str, value: float) -> float:
        if pd.isna(value):
            return np.nan
        low, high = meta["training_ranges"][name]
        if high <= low:
            return 0.5
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))

    fig, ax = plt.subplots(figsize=(5.2, 4.3), subplot_kw={"polar": True})
    fig.patch.set_facecolor("#101b29")
    ax.set_facecolor("#101b29")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(
        ["Age", "Heart rate", "Resp rate", "SBP", "SpO2", "Creatinine"],
        color="#e2e8f0",
        fontsize=8,
    )
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], color="#9fb0bf", fontsize=7)
    ax.set_ylim(0, 1)
    ax.grid(color="#435366", alpha=0.75)
    ax.spines["polar"].set_color("#435366")

    for label, color, linestyle in (
        ("Survived (n=93)", "#2dd4bf", "--"),
        ("Died (n=19)", "#fb7185", "--"),
    ):
        series = [normalize(name, OUTCOME_MEDIANS[label][name]) for name in RADAR_FEATURES]
        ax.plot(closed_angles, series + [series[0]], color=color, linestyle=linestyle,
                linewidth=1.5, label=label)

    patient = [normalize(name, values.get(name, np.nan)) for name in RADAR_FEATURES]
    ax.plot(closed_angles, patient + [patient[0]], color="#38bdf8", linewidth=2,
            marker="o", markersize=3.5, label="Current inputs")
    if all(np.isfinite(patient)):
        ax.fill(closed_angles, patient + [patient[0]], color="#38bdf8", alpha=0.14)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=1,
        frameon=False,
        labelcolor="#d6e0e8",
        fontsize=8,
    )
    fig.tight_layout()
    return fig


def number_field(name: str, meta: dict, column, disabled: bool = False) -> float:
    label, step = FIELDS[name]
    lo, hi = meta["training_ranges"][name]
    value = column.number_input(
        label,
        min_value=0.0,
        max_value=max(1000.0, hi),
        step=step,
        key=f"input_{name}",
        disabled=disabled,
        help=f"Observed training range: {lo:g} to {hi:g}. Units are not stated in the source.",
    )
    if not lo <= value <= hi:
        column.warning(f"Outside the training range ({lo:g} to {hi:g}); the estimate is unreliable.")
    return value


def predict_tab(model, meta: dict) -> None:
    st.caption("Inputs start at training medians. Units for measurements are not stated in the source.")
    inputs_col, estimate_col = st.columns([0.92, 1.35], gap="large")

    with inputs_col:
        with st.container(border=True):
            st.subheader("Patient parameters")
            st.caption("Adjust values to explore the saved model. This is not a clinical assessment.")

            st.markdown("**Demographics and history**")
            age = number_field("Age", meta, st)
            fhcd = st.selectbox(
                "Family history of ischemic heart disease (FHCD)",
                ["No", "Yes", "Not recorded"],
                key="input_FHCD",
                help="The source codes this field as 0/1 but does not document the coding.",
            )

            st.markdown("**Early vital signs · mean of first five readings**")
            values = {"Age": age}
            for name in ("HR", "RR", "SBP", "SpO2"):
                values[name] = number_field(name, meta, st)

            st.markdown("**Blood tests**")
            st.warning(
                "The source data show suspicious blood-test patterns by outcome. "
                "Their influence may be an artefact; see Model results."
            )
            no_labs = st.checkbox(
                "Blood tests unavailable",
                key="blood_tests_unavailable",
                help="When selected, the saved model receives missing values for these inputs.",
            )
            for name in LABS:
                value = number_field(name, meta, st, disabled=no_labs)
                values[name] = np.nan if no_labs else value
            values["FHCD"] = np.nan if fhcd == "Not recorded" else float(fhcd == "Yes")

    p_death, contrib = predict(model, meta, values)
    base_rate = meta["n_deaths"] / meta["n_patients"]
    delta_pp = (p_death - base_rate) * 100
    risk_percent = p_death * 100
    baseline_percent = base_rate * 100
    comparison = "Above" if delta_pp >= 0 else "Below"

    with estimate_col:
        summary_col, radar_col = st.columns([1.05, 0.95], gap="medium")
        with summary_col:
            st.markdown(
            f"""
            <section class="cg-monitor" aria-label="Model estimate">
              <div class="cg-monitor-heading">
                <span>Estimated probability of hospital death</span>
                <span class="cg-model-tag">Saved CatBoost model</span>
              </div>
              <div class="cg-primary-value">{risk_percent:.1f}%</div>
              <div class="cg-baseline-row">
                <div><span>Training-set death rate</span><strong>{baseline_percent:.1f}%</strong>
                  <small>{meta["n_deaths"]} of {meta["n_patients"]} patients</small></div>
                <div><span>Difference from cohort rate</span>
                  <strong>{delta_pp:+.1f} pp</strong><small>{comparison} the training-set rate</small></div>
              </div>
              <div class="cg-scale" role="img" aria-label="Estimate {risk_percent:.1f} percent; training-set rate {baseline_percent:.1f} percent">
                <span class="cg-scale-fill" style="width:{min(max(risk_percent, 0.0), 100.0):.2f}%"></span>
                <i class="cg-scale-marker" style="left:{min(max(baseline_percent, 0.0), 100.0):.2f}%"></i>
              </div>
              <div class="cg-scale-labels"><span>0%</span><span>Training-set rate marker</span><span>100%</span></div>
            </section>
            """,
            unsafe_allow_html=True,
            )
            st.info(
                "Research estimate only—not a diagnosis or a measure of safety. "
                "The model uses 112 patients from one hospital."
            )
            if no_labs:
                st.caption(
                    "Blood-test fields were passed as missing to the saved full model. "
                    "This is not a separately validated vitals-only model."
                )

        with radar_col:
            with st.container(border=True):
                st.markdown("**Input profile vs outcome-group medians**")
                st.caption("Range-scaled feature values")
                figure = radar_figure(values, meta)
                st.pyplot(figure, use_container_width=True)
                plt.close(figure)
                st.caption(
                    "Each axis is scaled to its training range; the shape is not a score. "
                    "Group medians are descriptive only. Blood-test patterns may be artefacts."
                )

        with st.container(border=True):
            st.subheader("What moved this estimate")
            st.caption(
                "SHAP contributions show how this model used each input (log-odds scale); "
                "they do not show cause and effect."
            )
            ordered = contrib.reindex(contrib.abs().sort_values().index)
            labels = {
                "Age": "Age",
                "Creatinine": "Creatinine",
                "Na": "Sodium (Na)",
                "Urea": "Urea",
                "K": "Potassium (K)",
                "FHCD": "Family history (FHCD)",
                "HR": "Heart rate",
                "RR": "Respiratory rate",
                "SBP": "Systolic blood pressure",
                "SpO2": "Oxygen saturation (SpO2)",
            }
            fig, ax = plt.subplots(figsize=(8, 4.2))
            ax.barh(
                [labels.get(name, name) for name in ordered.index],
                ordered.values,
                color=["#d97825" if value > 0 else "#3676a8" for value in ordered.values],
            )
            ax.axvline(0, color="#64748b", linewidth=0.8)
            ax.set_xlabel("SHAP value on model output (log-odds)")
            ax.set_facecolor("#ffffff")
            fig.patch.set_facecolor("#ffffff")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            selected = st.selectbox(
                "Select a feature to reset",
                options=list(meta["features"]),
                format_func=lambda name: labels.get(name, name),
                key="feature_to_reset",
            )
            st.button(
                "Reset selected feature to training median",
                on_click=reset_feature_to_median,
                args=(selected, meta),
                use_container_width=True,
            )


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
    model, meta = load_model()
    initialize_inputs(meta)
    st.markdown(
        """
        <style>
        .stApp { background: #f3f6f8; color: #172635; }
        .block-container { max-width: 1440px; padding-top: 1.6rem; padding-bottom: 2rem; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #fff; border-color: #d9e1e8; border-radius: 12px;
        }
        .cg-monitor {
            background: #101b29; border: 1px solid #263749; border-radius: 12px;
            color: #eef4f8; padding: 1.5rem;
        }
        .cg-monitor-heading {
            color: #b7c5d1; display: flex; flex-wrap: wrap; gap: .75rem;
            justify-content: space-between; font-size: .9rem;
        }
        .cg-model-tag {
            border: 1px solid #3b5064; border-radius: 999px;
            color: #c5d4e0; font-size: .75rem; padding: .2rem .65rem;
        }
        .cg-primary-value {
            color: #fff; font-family: ui-monospace, Consolas, monospace;
            font-size: clamp(2.8rem, 7vw, 4.25rem); font-weight: 700;
            letter-spacing: -.05em; line-height: 1.2; margin: .5rem 0 1.2rem;
        }
        .cg-baseline-row { display: grid; gap: 1rem; grid-template-columns: 1fr 1fr; }
        .cg-baseline-row div { display: flex; flex-direction: column; gap: .2rem; }
        .cg-baseline-row span, .cg-baseline-row small { color: #a9bac8; font-size: .78rem; }
        .cg-baseline-row strong {
            color: #f4f7fa; font-family: ui-monospace, Consolas, monospace; font-size: 1.35rem;
        }
        .cg-scale {
            background: #263749; border-radius: 999px; height: 10px;
            margin-top: 1.5rem; position: relative;
        }
        .cg-scale-fill {
            background: linear-gradient(90deg, #317da5, #55b4b1);
            border-radius: inherit; display: block; height: 100%;
        }
        .cg-scale-marker {
            background: #f5bb64; border: 1px solid #101b29; border-radius: 2px;
            height: 18px; position: absolute; top: -4px; width: 3px;
        }
        .cg-scale-labels {
            color: #a9bac8; display: flex; font-size: .7rem;
            justify-content: space-between; margin-top: .35rem;
        }
        @media (max-width: 640px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .cg-monitor { padding: 1.1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    heading, reset = st.columns([4, 1], vertical_alignment="center")
    heading.title("CardioGuard SL")
    heading.caption("Explainable estimate of hospital outcome for cardiac ward patients, Sri Lanka")
    reset.button(
        "Reset to medians",
        on_click=reset_to_medians,
        args=(meta,),
        use_container_width=True,
        help="Restore all input controls to the saved model's training medians.",
    )
    st.error(DISCLAIMER)
    for tab, render in zip(
        st.tabs(["Risk estimate", "Data exploration", "Model results", "About"]),
        [
            lambda: predict_tab(model, meta),
            eda_tab,
            results_tab,
            about_tab,
        ],
    ):
        with tab:
            render()


main()
