"""Turn the saved cv_*.json files into one markdown results table."""
from __future__ import annotations

import json

from src.config import ARTIFACT_DIR, REPORT_DIR


def main() -> None:
    rows, meta = [], None
    for g in ("baseline", "advanced"):
        p = ARTIFACT_DIR / "evaluation" / f"cv_{g}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text()); meta = d
        for name, r in d["results"].items():
            rows.append((g, name, r))
    lines = ["# Cross-validated results (patient level)", "",
             f"{meta['n_patients']} patients, {meta['n_minority']} in the minority class "
             f"(Outcome = 0 = hospital death, per the source paper). Validation: {meta['cv']}, seed {meta['seed']}.",
             "Mean ± SD across repeats; 95% CI = bootstrap over patients. "
             "Sensitivity/specificity are for the minority class at a threshold equal to "
             "the training-fold minority prevalence (not tuned on test data).", "",
             "| Group | Model | ROC-AUC (95% CI) | PR-AUC minority (95% CI) | Brier | Balanced acc. | Sens. | Spec. |",
             "|---|---|---|---|---|---|---|---|"]
    for g, name, r in rows:
        lines.append(
            f"| {g} | {name} | {r['roc_auc']['mean']:.3f} "
            f"({r['roc_auc_ci95'][0]:.2f}–{r['roc_auc_ci95'][1]:.2f}) | "
            f"{r['pr_auc_minority']['mean']:.3f} ({r['pr_auc_ci95'][0]:.2f}–{r['pr_auc_ci95'][1]:.2f}) | "
            f"{r['brier']['mean']:.3f} | {r['balanced_acc']['mean']:.3f} | "
            f"{r['sensitivity_minority']['mean']:.2f} | {r['specificity_minority']['mean']:.2f} |")
    lines += ["", "The CI is computed on repeat-averaged out-of-fold predictions, so it need not be centred on the per-repeat mean. "
              "Note: the Dummy model's ROC-AUC is not exactly 0.5 because its per-fold "
              "constant scores differ slightly when pooled; it is chance level.", ""]
    (REPORT_DIR / "results_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()


def variants_table() -> None:
    p = ARTIFACT_DIR / "evaluation" / "cv_variants.json"
    d = json.loads(p.read_text())
    lines = ["# Feature-set comparison (patient level, same CV splits for every row)", "",
             "All three feature sets were declared before evaluation; every result is reported.", "",
             "| Feature set | #feat | Model | ROC-AUC (95% CI) | PR-AUC, death (95% CI) | Brier | Balanced acc. |",
             "|---|---|---|---|---|---|---|"]
    for v, blk in d["variants"].items():
        for m, r in blk["results"].items():
            lines.append(
                f"| {v} | {blk['n_features']} | {m} | {r['roc_auc']['mean']:.3f} "
                f"({r['roc_auc_ci95'][0]:.2f}–{r['roc_auc_ci95'][1]:.2f}) | "
                f"{r['pr_auc_minority']['mean']:.3f} ({r['pr_auc_ci95'][0]:.2f}–{r['pr_auc_ci95'][1]:.2f}) | "
                f"{r['brier']['mean']:.3f} | {r['balanced_acc']['mean']:.3f} |")
    lines += ["", "Reading: intervals overlap heavily (19 deaths), so no feature set or model is "
              "shown to be better. Trajectory features (V2) did not help.", ""]
    (REPORT_DIR / "feature_set_comparison.md").write_text("\n".join(lines))


if __name__ == "__main__":
    variants_table()
