"""Does probability calibration help? Compare raw vs sigmoid (Platt) vs isotonic, all inside CV.

CalibratedClassifierCV is fitted only on each training fold (it cross-fits internally), so
the held-out patients never influence calibration. With about 15 deaths per training fold,
isotonic regression is expected to overfit; sigmoid has only two parameters.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from src.config import ARTIFACT_DIR, REPORT_DIR, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.evaluation.cv import MINORITY, assert_no_patient_overlap, evaluate, make_splits
from src.features.feature_sets import feature_sets
from src.features.patient_table import build_full_table
from src.models.definitions import make_catboost


def main(repeats: int = 10) -> None:
    tab = build_full_table(clean(load_raw())[0])
    cols = feature_sets(tab)["V3 paper_informed"]
    y = tab[TARGET].to_numpy()
    splits = make_splits(y, n_splits=5, n_repeats=repeats, seed=SEED)
    assert_no_patient_overlap(tab.index.to_numpy(), splits)
    models = {
        "CatBoost raw": make_catboost(),
        "CatBoost + sigmoid": CalibratedClassifierCV(make_catboost(), method="sigmoid", cv=3),
        "CatBoost + isotonic": CalibratedClassifierCV(make_catboost(), method="isotonic", cv=3),
    }
    res, oofs = {}, {}
    for name, m in models.items():
        res[name], oofs[name] = evaluate(m, tab[cols], y, splits, return_oof=True)
        r = res[name]
        print(f"{name:22s} Brier {r['brier']['mean']:.3f}  logloss {r['log_loss']['mean']:.3f}  "
              f"ROC-AUC {r['roc_auc']['mean']:.3f}  PR-AUC {r['pr_auc_minority']['mean']:.3f}", flush=True)
    (ARTIFACT_DIR / "evaluation" / "calibration.json").write_text(json.dumps(res, indent=2))

    is_death = (y == MINORITY).astype(int)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for name, p in oofs.items():
        frac, mean_p = calibration_curve(is_death, p, n_bins=5, strategy="quantile")
        ax.plot(mean_p, frac, marker="o", label=name)
    ax.set_xlabel("Predicted probability of death"); ax.set_ylabel("Observed fraction who died")
    ax.set_title("Calibration (out-of-fold, 112 patients, 19 deaths)")
    ax.legend(); fig.tight_layout()
    fig.savefig(REPORT_DIR / "figures" / "calibration_curve.png", dpi=120)


if __name__ == "__main__":
    main()
