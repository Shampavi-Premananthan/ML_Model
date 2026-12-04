"""Run patient-level repeated CV for a group of models and save aggregate results."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import ARTIFACT_DIR, ID_COL, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.evaluation.cv import assert_no_patient_overlap, make_splits
from src.evaluation.cv import evaluate
from src.features.patient_table import build_patient_table, feature_columns
from src.models.definitions import advanced_models, baseline_models

KEYS = ["roc_auc", "pr_auc_minority", "brier", "balanced_acc",
        "sensitivity_minority", "specificity_minority"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["baseline", "advanced"], required=True)
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    tab = build_patient_table(clean(load_raw())[0])
    X, y = tab[feature_columns(tab)], tab[TARGET].to_numpy()
    splits = make_splits(y, n_splits=5, n_repeats=args.repeats, seed=SEED)
    assert_no_patient_overlap(tab.index.to_numpy(), splits)

    models = baseline_models() if args.group == "baseline" else advanced_models()
    results = {}
    for name, model in models.items():
        results[name] = evaluate(model, X, y, splits)
        r = results[name]
        print(f"{name:40s} ROC-AUC {r['roc_auc']['mean']:.3f}±{r['roc_auc']['sd']:.3f} "
              f"CI{[round(v,2) for v in r['roc_auc_ci95']]}  "
              f"PR-AUC(min) {r['pr_auc_minority']['mean']:.3f}  "
              f"BalAcc {r['balanced_acc']['mean']:.3f}  Brier {r['brier']['mean']:.3f}  "
              f"[{r['runtime_s']}s]")
    out = ARTIFACT_DIR / "evaluation" / f"cv_{args.group}.json"
    out.write_text(json.dumps({"seed": SEED, "n_patients": len(y), "n_minority": int((y == 0).sum()),
                               "cv": f"RepeatedStratifiedKFold 5x{args.repeats}",
                               "results": results}, indent=2))


if __name__ == "__main__":
    main()
