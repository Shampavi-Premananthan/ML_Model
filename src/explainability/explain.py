"""Explainability: SHAP on the final model + permutation importance measured on held-out folds.

SHAP shows what the fitted model uses; it is NOT evidence of causation. Permutation
importance is computed on test folds only (never on training data), averaged over folds.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from sklearn.inspection import permutation_importance

from src.config import ARTIFACT_DIR, REPORT_DIR, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.evaluation.cv import make_splits
from src.features.feature_sets import feature_sets
from src.features.patient_table import build_full_table
from src.models.definitions import make_catboost
from src.models.train_final import META_PATH, MODEL_PATH


def main() -> None:
    meta = json.loads(META_PATH.read_text())
    tab = build_full_table(clean(load_raw())[0])
    cols = meta["features"]; X = tab[cols]; y = tab[TARGET].to_numpy()

    # ---- SHAP (positive value = pushes the prediction toward DEATH) ----
    model = CatBoostClassifier().load_model(str(MODEL_PATH))
    sv = shap.TreeExplainer(model).shap_values(X)      # log-odds of class 1 (= survived)
    sv_death = -np.asarray(sv)
    mean_abs = pd.Series(np.abs(sv_death).mean(axis=0), index=cols).sort_values(ascending=False)
    mean_abs.rename("mean_abs_shap").to_csv(REPORT_DIR / "shap_mean_abs.csv")
    plt.figure(); shap.summary_plot(sv_death, X, show=False, plot_size=(7, 4.5))
    plt.title("SHAP: effect on predicted risk of death (log-odds)"); plt.tight_layout()
    plt.savefig(REPORT_DIR / "figures" / "shap_summary.png", dpi=120); plt.close()

    # ---- permutation importance on held-out folds ----
    y_splits = make_splits(y, n_splits=5, n_repeats=3, seed=SEED)
    rows = []
    for _, tr, te in y_splits:
        m = make_catboost(**meta["hyperparameters"]).fit(X.iloc[tr], y[tr])
        pi = permutation_importance(m, X.iloc[te], y[te], scoring="roc_auc", n_repeats=20,
                                    random_state=SEED)
        rows.append(pi.importances_mean)
    pim = pd.DataFrame(rows, columns=cols)
    out = pd.DataFrame({"mean_AUC_drop": pim.mean(), "sd_across_folds": pim.std()})
    out = out.sort_values("mean_AUC_drop", ascending=False)
    out.to_csv(REPORT_DIR / "permutation_importance.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    out["mean_AUC_drop"][::-1].plot.barh(xerr=out["sd_across_folds"][::-1], ax=ax)
    ax.set_xlabel("Drop in held-out ROC-AUC when the feature is shuffled")
    ax.set_title("Permutation importance (5x3 CV folds)"); fig.tight_layout()
    fig.savefig(REPORT_DIR / "figures" / "permutation_importance.png", dpi=120)
    print("SHAP mean |value|:\n", mean_abs.round(3).to_string())
    print("\nPermutation importance:\n", out.round(3).to_string())


if __name__ == "__main__":
    main()
