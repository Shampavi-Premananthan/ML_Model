# Feature-set comparison (patient level, same CV splits for every row)

All three feature sets were declared before evaluation; every result is reported.

| Feature set | #feat | Model | ROC-AUC (95% CI) | PR-AUC, death (95% CI) | Brier | Balanced acc. |
|---|---|---|---|---|---|---|
| V1 early_mean | 21 | Random forest (baseline) | 0.844 (0.74–0.95) | 0.661 (0.49–0.86) | 0.107 | 0.701 |
| V1 early_mean | 21 | CatBoost | 0.815 (0.71–0.93) | 0.615 (0.44–0.83) | 0.104 | 0.721 |
| V1 early_mean | 21 | ExtraTrees | 0.719 (0.58–0.86) | 0.466 (0.27–0.70) | 0.133 | 0.613 |
| V2 early_trajectory | 29 | Random forest (baseline) | 0.826 (0.72–0.93) | 0.627 (0.44–0.83) | 0.110 | 0.675 |
| V2 early_trajectory | 29 | CatBoost | 0.786 (0.67–0.90) | 0.553 (0.36–0.78) | 0.113 | 0.689 |
| V2 early_trajectory | 29 | ExtraTrees | 0.723 (0.60–0.85) | 0.444 (0.26–0.67) | 0.130 | 0.659 |
| V3 paper_informed | 10 | Random forest (baseline) | 0.815 (0.71–0.93) | 0.596 (0.41–0.81) | 0.110 | 0.694 |
| V3 paper_informed | 10 | CatBoost | 0.803 (0.69–0.92) | 0.594 (0.41–0.81) | 0.106 | 0.731 |
| V3 paper_informed | 10 | ExtraTrees | 0.775 (0.65–0.90) | 0.552 (0.35–0.78) | 0.126 | 0.625 |

Reading: intervals overlap heavily (19 deaths), so no feature set or model is shown to be better. Trajectory features (V2) did not help.
