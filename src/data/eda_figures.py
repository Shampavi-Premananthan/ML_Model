"""EDA diagrams, saved to reports/figures/eda/. Descriptive only; all plots are aggregates.

Run:  python -m src.data.eda_figures
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ID_COL, N_FIRST_READINGS, REPORT_DIR, TARGET
from src.data.load_clean import clean, load_raw
from src.features.patient_table import STATIC_COLS, VITAL_COLS, build_patient_table

OUT = REPORT_DIR / "figures" / "eda"
LABELS = {0: "Died", 1: "Survived"}
COLORS = {"Died": "#c0392b", "Survived": "#2471a3"}


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def class_balance(tab):
    n = tab[TARGET].map(LABELS).value_counts().reindex(["Survived", "Died"])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(n.index, n.values, color=[COLORS[i] for i in n.index])
    ax.bar_label(bars, labels=[f"{v} ({v / n.sum():.0%})" for v in n.values])
    ax.set_ylabel("Patients"); ax.set_ylim(0, n.max() * 1.15)
    ax.set_title(f"Outcome of the {n.sum()} patients")
    _save(fig, "01_class_balance.png")


def missing_values(cleaned):
    miss = cleaned.drop(columns=[ID_COL, TARGET]).isna().mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.barh(miss.index, miss.values, color="#7f8c8d")
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    ax.set_xlabel("Missing values after cleaning (% of rows)")
    ax.set_xlim(0, miss.max() * 1.15); ax.set_title("Missing data by column")
    _save(fig, "02_missing_values.png")


def distributions(tab):
    cols = ["Age", "HR", "RR", "SBP", "SpO2", "Creatinine", "Urea", "Na", "K"]
    data = tab.assign(group=tab[TARGET].map(LABELS))
    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    for ax, c in zip(axes.ravel(), cols):
        sns.boxplot(data=data, x="group", y=c, order=["Survived", "Died"], hue="group",
                    palette=COLORS, legend=False, ax=ax, width=0.55)
        ax.set_title(c); ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle("Patient-level values by outcome (vitals: mean of first 5 readings)")
    _save(fig, "03_distributions_by_outcome.png")


def correlations(tab):
    cols = ["Age", "HR", "RR", "SBP", "DBP", "SpO2", "Na", "K", "Cl", "Urea", "Creatinine", TARGET]
    corr = tab[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), annot=True, fmt=".2f",
                cmap="RdBu_r", vmin=-1, vmax=1, annot_kws={"size": 8}, ax=ax)
    ax.set_title("Spearman correlation, patient level (Outcome: 1 = survived)")
    _save(fig, "04_correlation_heatmap.png")


def categorical(tab):
    cols = ["Gender", "Alcoholic", "Smoke", "FHCD", "TriageScore", "GCS"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, c in zip(axes.ravel(), cols):
        s = tab[[c, TARGET]].dropna()
        key = s[c]
        if c == "GCS":
            key = pd.Series(np.where(s[c] < 15, "<15", "15"), index=s.index)
        else:
            key = key.round().astype(int).astype(str)
        g = (s[TARGET] == 0).groupby(key).agg(["mean", "sum", "count"])
        bars = ax.bar(g.index, g["mean"] * 100, color="#c0392b")
        ax.bar_label(bars, labels=[f"{int(d)}/{int(n)}" for d, n in zip(g["sum"], g["count"])],
                     fontsize=8)
        ax.set_title(c); ax.set_ylim(0, max(g["mean"].max() * 125, 10))
        ax.set_ylabel("Died (%)")
    fig.suptitle("Death rate by category (labels: deaths / patients; coding as in source)")
    _save(fig, "05_death_rate_by_category.png")


def early_trends(cleaned):
    early = cleaned.groupby(ID_COL).head(N_FIRST_READINGS).copy()
    early["reading"] = early.groupby(ID_COL).cumcount() + 1
    early["group"] = early[TARGET].map(LABELS)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, c in zip(axes.ravel(), ["HR", "RR", "SBP", "SpO2"]):
        sns.lineplot(data=early, x="reading", y=c, hue="group", palette=COLORS, marker="o",
                     errorbar=("ci", 95), seed=42, ax=ax)
        ax.set_xticks(range(1, N_FIRST_READINGS + 1)); ax.set_title(c)
        ax.set_xlabel("Reading number"); ax.set_ylabel(""); ax.legend(title="", fontsize=8)
    fig.suptitle("Mean of the first 5 readings by outcome (bands: 95% CI)")
    _save(fig, "06_early_vital_trends.png")


def univariate(tab):
    from sklearn.metrics import roc_auc_score
    auc = {}
    for c in [c for c in tab.columns if c != TARGET]:
        s = tab[[c, TARGET]].dropna()
        auc[c] = roc_auc_score(s[TARGET] == 0, s[c])
    auc = pd.Series(auc)
    auc = auc.reindex((auc - 0.5).abs().sort_values().index).tail(12)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(auc.index, auc.values - 0.5, left=0.5,
            color=["#c0392b" if v > 0.5 else "#2471a3" for v in auc.values])
    ax.axvline(0.5, color="black", linewidth=0.8); ax.set_xlim(0.2, 0.8)
    ax.set_xlabel("Single-feature ROC-AUC for death (right: higher value, more deaths)")
    ax.set_title("Strongest single features (descriptive only)")
    _save(fig, "07_single_feature_separation.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    cleaned, _ = clean(load_raw())
    tab = build_patient_table(cleaned)
    assert set(STATIC_COLS + VITAL_COLS) <= set(tab.columns)
    class_balance(tab); missing_values(cleaned); distributions(tab); correlations(tab)
    categorical(tab); early_trends(cleaned); univariate(tab)
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
