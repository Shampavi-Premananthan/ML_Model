"""Train the final CatBoost model on all 112 patients and save it with its metadata.

Hyperparameters = the most frequently chosen *joint* configuration across the outer folds of
the nested CV (so they were selected without looking at any outer test patient).
Performance numbers must come from the nested CV, NOT from this model (it is trained on
every patient, so its training performance is meaningless).
"""
from __future__ import annotations

import collections
import json

from src.config import ARTIFACT_DIR, SEED, TARGET
from src.data.load_clean import clean, load_raw
from src.features.feature_sets import feature_sets
from src.features.patient_table import build_full_table
from src.models.definitions import make_catboost

MODEL_PATH = ARTIFACT_DIR / "model" / "catboost_v3.cbm"
META_PATH = ARTIFACT_DIR / "model" / "model_meta.json"


def modal_params() -> dict:
    d = json.loads((ARTIFACT_DIR / "evaluation" / "nested_catboost.json").read_text())
    chosen = d["results"]["chosen_params_per_outer_fold"]
    key = lambda c: json.dumps(c, sort_keys=True)
    best, n = collections.Counter(key(c) for c in chosen).most_common(1)[0]
    return json.loads(best), n, len(chosen)


def main() -> None:
    tab = build_full_table(clean(load_raw())[0])
    cols = feature_sets(tab)["V3 paper_informed"]
    y = tab[TARGET].to_numpy()
    params, n, total = modal_params()
    model = make_catboost(**params).fit(tab[cols], y)
    model.save_model(str(MODEL_PATH))
    X = tab[cols]
    meta = {
        "features": cols,
        "target": "Outcome (0 = hospital death, 1 = survived; coding from the source paper)",
        "class_order": [int(c) for c in model.classes_],
        "hyperparameters": params,
        "hyperparameter_selection": f"most common joint config in {n} of {total} outer CV folds",
        "n_patients": int(len(y)), "n_deaths": int((y == 0).sum()), "seed": SEED,
        "training_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in cols},
        "training_medians": {c: float(X[c].median()) for c in cols},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print("saved", MODEL_PATH.name, "params", params, f"({n}/{total} folds)")


if __name__ == "__main__":
    main()
