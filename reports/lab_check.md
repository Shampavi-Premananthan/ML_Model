# Blood-test data check

## Most common patient-level value, by outcome

| Column | Died | Survived |
|---|---|---|
| Na | 135 in 4/19 | 138 in 14/93 |
| K | 4 in 11/19 | 4 in 65/93 |
| Cl | 103 in 12/19 | 104 in 28/93 |
| Urea | 40 in 12/19 | 41 in 29/93 |
| Creatinine | 91 in 4/19 | 91 in 27/93 |

## Same patient-level CV (5x10) with and without blood tests

| Features | Model | ROC-AUC (95% CI) | PR-AUC, death | Brier | Balanced acc. |
|---|---|---|---|---|---|
| All 10 features | CatBoost | 0.803 (0.69-0.92) | 0.594 | 0.106 | 0.731 |
| All 10 features | Random forest | 0.815 (0.71-0.93) | 0.596 | 0.110 | 0.694 |
| Without blood tests | CatBoost | 0.795 (0.68-0.92) | 0.498 | 0.121 | 0.710 |
| Without blood tests | Random forest | 0.800 (0.69-0.91) | 0.530 | 0.119 | 0.706 |
| Blood tests only | CatBoost | 0.832 (0.72-0.94) | 0.647 | 0.096 | 0.756 |
| Blood tests only | Random forest | 0.864 (0.77-0.95) | 0.652 | 0.102 | 0.748 |
