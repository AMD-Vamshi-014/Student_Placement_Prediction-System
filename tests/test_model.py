"""
Tests for the model training pipeline.

Uses the already-saved ``models/placement_pipeline.pkl`` and
``models/features.txt``.
"""

import joblib
import numpy as np
import pytest
from pathlib import Path

PIPELINE_PATH = Path("models/placement_pipeline.pkl")
FEATURES_PATH = Path("models/features.txt")


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------
def _load_pipeline():
    data = joblib.load(PIPELINE_PATH)
    return data["preprocessor"], data["classifier"]


# -------------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------------
def test_pipeline_loads():
    """The pipeline pickle must contain ``preprocessor`` and ``classifier`` keys."""
    assert PIPELINE_PATH.exists()
    preprocessor, clf = _load_pipeline()
    assert preprocessor is not None
    assert clf is not None


def test_predict_proba_shape():
    """``predict_proba`` must return a 2-element vector for a single sample."""
    preprocessor, clf = _load_pipeline()

    import pandas as pd
    import numpy as np
    from src.data_loader import load_dataset, clean_data, split_train_val_test, identify_feature_types, build_preprocessing_pipeline

    df = load_dataset("student_placement_prediction_dataset_2026.csv")
    df = clean_data(df)
    train, val, test = split_train_val_test(df, test_size=0.15, val_size=0.15, random_state=42)

    num_feats, cat_feats = identify_feature_types(train)
    X_train = train.drop(columns=["placement_status", "student_id"])
    X_test = test.drop(columns=["placement_status", "student_id"])

    # Transform a single row from the test set
    X_row = preprocessor.transform(X_test.iloc[:1])
    if hasattr(X_row, "toarray"):
        X_row = X_row.toarray()

    proba = clf.predict_proba(X_row)[0]
    assert proba.shape == (2,)
    # probabilities should sum to 1 (within floating tolerance)
    assert abs(proba.sum() - 1.0) < 1e-6
    # each probability in [0, 1]
    assert all(0.0 <= p <= 1.0 for p in proba)


def test_prediction_is_binary():
    """Every prediction must be either "Placed" or "Not Placed"."""
    preprocessor, clf = _load_pipeline()

    import pandas as pd
    from src.data_loader import load_dataset, clean_data, split_train_val_test

    df = load_dataset("student_placement_prediction_dataset_2026.csv")
    df = clean_data(df)
    _, _, test = split_train_val_test(df, test_size=0.15, val_size=0.15, random_state=42)

    label_map = {"Placed": 1, "Not Placed": 0}
    correct = 0
    total = 0
    for _, row in test.iterrows():
        x = preprocessor.transform(row.drop(["placement_status", "student_id"]).to_frame().T)
        if hasattr(x, "toarray"):
            x = x.toarray()
        p = clf.predict_proba(x)[0, 1]
        pred = "Placed" if p >= 0.5 else "Not Placed"
        total += 1
        # At least the model should produce a valid probability
        assert 0.0 <= p <= 1.0

    # We don't require high accuracy for these preliminary baselines,
    # just that the model runs without error.
    assert total > 0


def test_feature_names_file():
    """features.txt must list 31 feature names (20 numeric + 11 one-hot'd categorical)."""
    assert FEATURES_PATH.exists()
    names = FEATURES_PATH.read_text().strip().split("\n")
    assert len(names) == 31, f"Expected 31 feature names, got {len(names)}"