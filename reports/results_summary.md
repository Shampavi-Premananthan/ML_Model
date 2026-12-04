# Cross-validated results (patient level)

112 patients, 19 in the minority class (Outcome = 0 = hospital death, per the source paper). Validation: RepeatedStratifiedKFold 5x10, seed 42.
Mean ± SD across repeats; 95% CI = bootstrap over patients. Sensitivity/specificity are for the minority class at a threshold equal to the training-fold minority prevalence (not tuned on test data).

| Group | Model | ROC-AUC (95% CI) | PR-AUC minority (95% CI) | Brier | Balanced acc. | Sens. | Spec. |
|---|---|---|---|---|---|---|---|
| baseline | Dummy (class prior) | 0.472 (0.25–0.56) | 0.161 (0.09–0.32) | 0.141 | 0.500 | 1.00 | 0.00 |
| baseline | Decision tree (depth 3) | 0.687 (0.67–0.89) | 0.340 (0.30–0.73) | 0.203 | 0.663 | 0.62 | 0.71 |
| baseline | Random forest | 0.844 (0.74–0.95) | 0.661 (0.49–0.86) | 0.107 | 0.701 | 0.88 | 0.52 |
| advanced | CatBoost | 0.815 (0.71–0.93) | 0.615 (0.44–0.83) | 0.104 | 0.721 | 0.56 | 0.88 |
| advanced | ExtraTrees | 0.719 (0.58–0.86) | 0.466 (0.27–0.70) | 0.133 | 0.613 | 0.82 | 0.40 |
| advanced | Soft voting (CatBoost + ExtraTrees) | 0.775 (0.65–0.91) | 0.591 (0.39–0.80) | 0.108 | 0.677 | 0.68 | 0.67 |

The CI is computed on repeat-averaged out-of-fold predictions, so it need not be centred on the per-repeat mean. Note: the Dummy model's ROC-AUC is not exactly 0.5 because its per-fold constant scores differ slightly when pooled; it is chance level.
