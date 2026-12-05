"""Univariate exploration on the patient table. Descriptive only, no model selection."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import REPORT_DIR, TARGET
from src.data.load_clean import clean, load_raw
from src.features.patient_table import build_patient_table, feature_columns


def main() -> None:
    tab = build_patient_table(clean(load_raw())[0])
    feats = feature_columns(tab)
    rows = []
    for f in feats:
        x = tab[f]
        auc = roc_auc_score(tab[TARGET], x)
        rows.append({"feature": f, "median_outcome0": x[tab[TARGET] == 0].median(),
                     "median_outcome1": x[tab[TARGET] == 1].median(),
                     "univariate_AUC_for_Outcome1": round(auc, 3),
                     "separation": round(abs(auc - 0.5), 3)})
    res = pd.DataFrame(rows).sort_values("separation", ascending=False)
    res.to_csv(REPORT_DIR / "univariate_summary.csv", index=False)
    top = res.head(6).feature.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, f in zip(axes.ravel(), top):
        tab.boxplot(column=f, by=TARGET, ax=ax)
        ax.set_title(f); ax.set_xlabel("Outcome (as coded in source)")
    plt.suptitle("Top univariate separators (descriptive only; n=112 patients)")
    plt.tight_layout()
    fig.savefig(REPORT_DIR / "figures" / "univariate_top6.png", dpi=120)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
