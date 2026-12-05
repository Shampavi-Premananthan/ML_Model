"""Nested-CV evaluation of tuned CatBoost vs tuned random forest on the V3 feature set."""
from __future__ import annotations

import argparse
import json

from src.config import ARTIFACT_DIR, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.evaluation.cv import assert_no_patient_overlap, evaluate, make_splits
from src.features.feature_sets import feature_sets
from src.features.patient_table import build_full_table
from src.models import tuning


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["catboost", "rf"], required=True)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    tab = build_full_table(clean(load_raw())[0])
    cols = feature_sets(tab)["V3 paper_informed"]
    y = tab[TARGET].to_numpy()
    splits = make_splits(y, n_splits=5, n_repeats=a.repeats, seed=SEED)
    assert_no_patient_overlap(tab.index.to_numpy(), splits)
    model = tuning.tuned_catboost() if a.model == "catboost" else tuning.tuned_random_forest()
    r = evaluate(model, tab[cols], y, splits)
    space = tuning.CATBOOST_SPACE if a.model == "catboost" else tuning.RF_SPACE
    out = {"model": a.model, "features": "V3 paper_informed", "seed": SEED,
           "outer_cv": f"RepeatedStratifiedKFold 5x{a.repeats}",
           "inner_cv": f"RepeatedStratifiedKFold {tuning.INNER_CV_SPLITS}x{tuning.INNER_CV_REPEATS}",
           "inner_scoring": tuning.INNER_SCORING,
           "n_iter": tuning.N_ITER_CATBOOST if a.model == "catboost" else tuning.N_ITER_RF,
           "search_space": {k: [str(v) for v in vs] for k, vs in space.items()}, "results": r}
    (ARTIFACT_DIR / "evaluation" / f"nested_{a.model}.json").write_text(json.dumps(out, indent=2))
    print(f"{a.model}: ROC-AUC {r['roc_auc']['mean']:.3f} CI{[round(v,2) for v in r['roc_auc_ci95']]} "
          f"PR-AUC {r['pr_auc_minority']['mean']:.3f} Brier {r['brier']['mean']:.3f} "
          f"BalAcc {r['balanced_acc']['mean']:.3f}  [{r['runtime_s']}s]")


if __name__ == "__main__":
    main()
