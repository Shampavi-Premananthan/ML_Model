"""Data-quality check on the blood-test columns, and a sensitivity analysis without them.

Several lab columns show one dominant value that differs by outcome (e.g. Urea 40 among
patients who died, 41 among survivors). That pattern would arise if missing values had been
filled in per outcome class before publication. The file alone cannot confirm this, so we
report the counts and re-run the same patient-level CV with and without the labs.

Run:  python -m src.evaluation.lab_check
"""
from __future__ import annotations

import json

from src.config import ARTIFACT_DIR, REPORT_DIR, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.evaluation.cv import assert_no_patient_overlap, evaluate, make_splits
from src.features.feature_sets import feature_sets
from src.features.patient_table import build_full_table
from src.models.definitions import baseline_models, make_catboost

LABS = ["Na", "K", "Cl", "Urea", "Creatinine"]


def main() -> None:
    tab = build_full_table(clean(load_raw())[0])
    y = tab[TARGET].to_numpy()
    splits = make_splits(y, n_splits=5, n_repeats=10, seed=SEED)
    assert_no_patient_overlap(tab.index.to_numpy(), splits)

    modes = {}
    for col in LABS:
        modes[col] = {}
        for outcome, label in [(0, "died"), (1, "survived")]:
            s = tab.loc[tab[TARGET] == outcome, col]
            counts = s.value_counts()
            modes[col][label] = {"value": float(counts.index[0]), "patients": int(counts.iloc[0]),
                                 "of": int(len(s))}

    v3 = feature_sets(tab)["V3 paper_informed"]
    sets = {"All 10 features": v3,
            "Without blood tests": [c for c in v3 if c not in LABS],
            "Blood tests only": [c for c in v3 if c in LABS]}
    results = {}
    for set_name, cols in sets.items():
        for model_name, model in [("CatBoost", make_catboost()),
                                  ("Random forest", baseline_models()["Random forest"])]:
            results[f"{set_name} | {model_name}"] = evaluate(model, tab[cols], y, splits)

    (ARTIFACT_DIR / "evaluation" / "lab_check.json").write_text(
        json.dumps({"most_common_value": modes, "results": results}, indent=2), encoding="utf-8")

    lines = ["# Blood-test data check", "", "## Most common patient-level value, by outcome", "",
             "| Column | Died | Survived |", "|---|---|---|"]
    for col, m in modes.items():
        cell = lambda d: f"{d['value']:g} in {d['patients']}/{d['of']}"
        lines.append(f"| {col} | {cell(m['died'])} | {cell(m['survived'])} |")
    lines += ["", "## Same patient-level CV (5x10) with and without blood tests", "",
              "| Features | Model | ROC-AUC (95% CI) | PR-AUC, death | Brier | Balanced acc. |",
              "|---|---|---|---|---|---|"]
    for key, r in results.items():
        f, m = key.split(" | ")
        lines.append(f"| {f} | {m} | {r['roc_auc']['mean']:.3f} "
                     f"({r['roc_auc_ci95'][0]:.2f}-{r['roc_auc_ci95'][1]:.2f}) | "
                     f"{r['pr_auc_minority']['mean']:.3f} | {r['brier']['mean']:.3f} | "
                     f"{r['balanced_acc']['mean']:.3f} |")
    (REPORT_DIR / "lab_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
