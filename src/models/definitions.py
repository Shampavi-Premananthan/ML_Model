"""Model definitions: simple baselines and advanced candidates.

All sklearn-style estimators sit inside a Pipeline with a median imputer that is fitted
only on the training fold. CatBoost handles missing values itself.
"""
from __future__ import annotations

from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


def _with_imputer(est):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", est)])


def make_catboost(**overrides) -> CatBoostClassifier:
    params = dict(depth=4, iterations=300, learning_rate=0.03, l2_leaf_reg=5.0,
                  random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=2)
    params.update(overrides)
    return CatBoostClassifier(**params)


def make_extratrees(**overrides) -> Pipeline:
    params = dict(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                  class_weight="balanced_subsample", random_state=SEED, n_jobs=2)
    params.update(overrides)
    return _with_imputer(ExtraTreesClassifier(**params))


def make_voting() -> VotingClassifier:
    return VotingClassifier(
        estimators=[("catboost", make_catboost()), ("extratrees", make_extratrees())],
        voting="soft",
    )


def baseline_models() -> dict:
    return {
        "Dummy (class prior)": DummyClassifier(strategy="prior"),
        "Decision tree (depth 3)": _with_imputer(DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=SEED)),
        "Random forest": _with_imputer(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=2)),
    }


def advanced_models() -> dict:
    return {
        "CatBoost": make_catboost(),
        "ExtraTrees": make_extratrees(),
        "Soft voting (CatBoost + ExtraTrees)": make_voting(),
    }
