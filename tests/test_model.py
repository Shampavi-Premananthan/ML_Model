import json

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier

from src.models.train_final import META_PATH, MODEL_PATH

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model artifact not built")


@needs_model
def test_model_loads_and_predicts_valid_probabilities_without_retraining():
    meta = json.loads(META_PATH.read_text())
    model = CatBoostClassifier().load_model(str(MODEL_PATH))
    row = pd.DataFrame([meta["training_medians"]])[meta["features"]]
    proba = model.predict_proba(row)
    assert proba.shape == (1, 2)
    assert np.isclose(proba.sum(), 1.0) and (proba >= 0).all() and (proba <= 1).all()
    assert [int(c) for c in model.classes_] == meta["class_order"] == [0, 1]


@needs_model
def test_meta_lists_exactly_the_model_features_and_ranges():
    meta = json.loads(META_PATH.read_text())
    model = CatBoostClassifier().load_model(str(MODEL_PATH))
    assert list(model.feature_names_) == meta["features"]
    assert set(meta["training_ranges"]) == set(meta["features"])
    assert meta["n_patients"] == 112 and meta["n_deaths"] == 19
