"""Evaluate pre-specified feature sets with the same patient-level CV splits."""
from __future__ import annotations

import json

from catboost import CatBoostClassifier  # noqa: F401  (import check)

from src.config import ARTIFACT_DIR, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.evaluation.cv import assert_no_patient_overlap, evaluate, make_splits
from src.features.feature_sets import feature_sets
from src.features.patient_table import build_full_table
from src.models.definitions import baseline_models, make_catboost, make_extratrees


def main() -> None:
    tab = build_full_table(clean(load_raw())[0])
    y = tab[TARGET].to_numpy()
    splits = make_splits(y, n_splits=5, n_repeats=10, seed=SEED)
    assert_no_patient_overlap(tab.index.to_numpy(), splits)
    models = {"Random forest (baseline)": baseline_models()["Random forest"],
              "CatBoost": make_catboost(), "ExtraTrees": make_extratrees()}
    out = {}
    for vname, cols in feature_sets(tab).items():
        out[vname] = {"n_features": len(cols), "results": {}}
        for mname, model in models.items():
            r = evaluate(model, tab[cols], y, splits)
            out[vname]["results"][mname] = r
            print(f"{vname:22s} ({len(cols):2d} feats) {mname:26s} ROC-AUC {r['roc_auc']['mean']:.3f} "
                  f"CI{[round(v, 2) for v in r['roc_auc_ci95']]}  PR-AUC {r['pr_auc_minority']['mean']:.3f}  "
                  f"Brier {r['brier']['mean']:.3f}  BalAcc {r['balanced_acc']['mean']:.3f}", flush=True)
    (ARTIFACT_DIR / "evaluation" / "cv_variants.json").write_text(json.dumps(
        {"seed": SEED, "cv": "RepeatedStratifiedKFold 5x10", "variants": out}, indent=2))


if __name__ == "__main__":
    main()
