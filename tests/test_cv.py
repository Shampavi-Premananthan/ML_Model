import numpy as np

from src.evaluation.cv import assert_no_patient_overlap, make_splits


def test_splits_never_share_patients_and_cover_everyone_each_repeat():
    y = np.array([0] * 19 + [1] * 93)
    ids = np.arange(1, 113)
    splits = make_splits(y, n_splits=5, n_repeats=3, seed=1)
    assert_no_patient_overlap(ids, splits)
    for r in range(3):
        tested = np.concatenate([te for rr, _, te in splits if rr == r])
        assert sorted(tested) == list(range(112))  # each patient tested exactly once


def test_every_test_fold_contains_both_classes():
    y = np.array([0] * 19 + [1] * 93)
    for _, _, te in make_splits(y, n_splits=5, n_repeats=2, seed=1):
        assert set(y[te]) == {0, 1}
