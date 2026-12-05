"""Hyperparameter search spaces and tuned-estimator factories.

Tuning is done with RandomizedSearchCV *inside* every training fold, so the outer test
patients never influence the chosen hyperparameters (nested cross-validation).
The search spaces are deliberately small: only 112 patients / 19 deaths.
"""
from __future__ import annotations

from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold

from src.config import SEED
from src.models.definitions import make_catboost, baseline_models

INNER_CV_SPLITS, INNER_CV_REPEATS = 3, 2
N_ITER_CATBOOST = 10
N_ITER_RF = 8
INNER_SCORING = "neg_log_loss"  # a proper scoring rule; less noisy than AUC with few deaths

CATBOOST_SPACE = {
    "depth": [2, 3, 4, 6],
    "learning_rate": [0.02, 0.05, 0.1],
    "iterations": [100, 200, 300],
    "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
    "random_strength": [0.5, 1.0, 2.0],
}

RF_SPACE = {
    "model__min_samples_leaf": [1, 2, 3, 5, 8],
    "model__max_depth": [3, 5, 8, None],
    "model__max_features": ["sqrt", 0.5, 1.0],
}


def _inner_cv(seed: int = SEED):
    return RepeatedStratifiedKFold(n_splits=INNER_CV_SPLITS, n_repeats=INNER_CV_REPEATS,
                                   random_state=seed)


def tuned_catboost(n_iter: int = N_ITER_CATBOOST, seed: int = SEED) -> RandomizedSearchCV:
    return RandomizedSearchCV(make_catboost(), CATBOOST_SPACE, n_iter=n_iter,
                              cv=_inner_cv(seed), scoring=INNER_SCORING, refit=True,
                              random_state=seed, n_jobs=1, error_score="raise")


def tuned_random_forest(n_iter: int = N_ITER_RF, seed: int = SEED) -> RandomizedSearchCV:
    rf = baseline_models()["Random forest"]
    rf.set_params(model__n_estimators=200)
    return RandomizedSearchCV(rf, RF_SPACE, n_iter=n_iter, cv=_inner_cv(seed),
                              scoring=INNER_SCORING, refit=True, random_state=seed,
                              n_jobs=1, error_score="raise")
