"""Patient-level repeated stratified cross-validation with honest uncertainty.

The modelling table has ONE row per patient, so splitting rows == splitting patients and
no patient can appear in both train and test. `assert_no_patient_overlap` checks it.

Minority class: Outcome == 0 = hospital death per the source paper (19 of 112 patients). We report PR-AUC for that class
because accuracy is misleading when 83% of patients share one label.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold

from src.config import SEED

MINORITY = 0


def make_splits(y: np.ndarray, n_splits: int = 5, n_repeats: int = 10, seed: int = SEED):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    out = []
    for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        out.append((i // n_splits, tr, te))
    return out


def assert_no_patient_overlap(ids: np.ndarray, splits) -> None:
    for _, tr, te in splits:
        assert not set(ids[tr]) & set(ids[te]), "patient present in both train and test"


def _minority_proba(model, X) -> np.ndarray:
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(MINORITY)]


def _metrics(y_true: np.ndarray, p_min: np.ndarray, y_pred_min: np.ndarray) -> dict:
    is_min = (y_true == MINORITY).astype(int)
    tp = int(((y_pred_min == 1) & (is_min == 1)).sum())
    fn = int(((y_pred_min == 0) & (is_min == 1)).sum())
    tn = int(((y_pred_min == 0) & (is_min == 0)).sum())
    fp = int(((y_pred_min == 1) & (is_min == 0)).sum())
    return {
        "roc_auc": roc_auc_score(is_min, p_min),
        "pr_auc_minority": average_precision_score(is_min, p_min),
        "brier": brier_score_loss(is_min, p_min),
        "log_loss": log_loss(is_min, np.clip(p_min, 1e-6, 1 - 1e-6)),
        "balanced_acc": balanced_accuracy_score(is_min, y_pred_min),
        "sensitivity_minority": tp / (tp + fn) if tp + fn else np.nan,
        "specificity_minority": tn / (tn + fp) if tn + fp else np.nan,
    }


def evaluate(model, X: pd.DataFrame, y: np.ndarray, splits, n_boot: int = 2000, seed: int = SEED,
             return_oof: bool = False):
    """Out-of-fold predictions per repeat -> metrics per repeat -> mean/sd, plus bootstrap CI."""
    t0 = time.time()
    n_repeats = max(r for r, _, _ in splits) + 1
    oof_p = np.full((n_repeats, len(y)), np.nan)
    oof_pred = np.full((n_repeats, len(y)), -1)
    chosen = []  # hyperparameters picked inside each outer training fold (tuned models only)
    for r, tr, te in splits:
        m = clone(model).fit(X.iloc[tr], y[tr])
        if hasattr(m, "best_params_"):
            chosen.append({k: (v if v is None or isinstance(v, (int, float, str)) else str(v)) for k, v in m.best_params_.items()})
        p = _minority_proba(m, X.iloc[te])
        thr = float((y[tr] == MINORITY).mean())  # training-fold prevalence, never tuned on test
        oof_p[r, te] = p
        oof_pred[r, te] = (p >= thr).astype(int)
    per_repeat = pd.DataFrame([_metrics(y, oof_p[r], oof_pred[r]) for r in range(n_repeats)])
    summary = {k: {"mean": float(per_repeat[k].mean()), "sd": float(per_repeat[k].std(ddof=1))}
               for k in per_repeat}
    # bootstrap patients on repeat-averaged OOF probability
    mean_p = oof_p.mean(axis=0)
    is_min = (y == MINORITY).astype(int)
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if is_min[idx].sum() in (0, len(idx)):
            continue
        aucs.append(roc_auc_score(is_min[idx], mean_p[idx]))
        aps.append(average_precision_score(is_min[idx], mean_p[idx]))
    summary["roc_auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    summary["pr_auc_ci95"] = [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))]
    summary["runtime_s"] = round(time.time() - t0, 1)
    if chosen:
        summary["chosen_params_per_outer_fold"] = chosen
    if return_oof:
        return summary, mean_p
    return summary
