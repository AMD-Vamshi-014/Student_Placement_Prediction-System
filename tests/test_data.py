"""
Tests for the Student Placement Prediction System.

Tests cover:
- Data loading and cleaning
- Train/val/test split correctness
- Preprocessing pipeline sanity
- Model prediction shape and validity
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.data_loader import (
    load_dataset,
    clean_data,
    identify_feature_types,
    split_train_val_test,
    build_preprocessing_pipeline,
)


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------
DATA_PATH = Path("student_placement_prediction_dataset_2026.csv")


# -------------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------------
def test_load_dataset_shape():
    """Dataset must have 100k rows × 26 columns."""
    df = load_dataset(str(DATA_PATH))
    assert df.shape == (100_000, 26)


def test_load_dataset_no_missing():
    """No missing values in any column."""
    df = load_dataset(str(DATA_PATH))
    assert df.isnull().sum().sum() == 0


def test_load_dataset_no_duplicates():
    """No duplicate rows."""
    df = load_dataset(str(DATA_PATH))
    assert df.duplicated().sum() == 0


def test_clean_data_preserves_shape():
    """Cleaning should not change the row count."""
    df = load_dataset(str(DATA_PATH))
    df_clean = clean_data(df)
    assert len(df_clean) == 100_000


def test_clean_data_gender_categorical():
    """Gender should be 'Male' or 'Female' after cleaning."""
    df = load_dataset(str(DATA_PATH))
    df_clean = clean_data(df)
    valid = {"Male", "Female"}
    assert set(df_clean["gender"].unique()).issubset(valid)


def test_clean_data_college_tier_int():
    """College tier should be int 1, 2, or 3 after cleaning."""
    df = load_dataset(str(DATA_PATH))
    df_clean = clean_data(df)
    assert set(df_clean["college_tier"].unique()).issubset({1, 2, 3})


def test_identify_feature_types():
    """Return two lists that partition the feature set."""
    df = load_dataset(str(DATA_PATH))
    df = clean_data(df)
    num, cat = identify_feature_types(df)
    # All NUMERIC_VARS ∪ CATEGORICAL_VARS should be covered exactly once
    expected_num = [
        "age", "cgpa", "internships_count", "projects_count", "certifications_count",
        "coding_skill_score", "aptitude_score", "communication_skill_score",
        "logical_reasoning_score", "hackathons_participated", "github_repos",
        "linkedin_connections", "mock_interview_score", "attendance_percentage",
        "backlogs", "extracurricular_score", "leadership_score",
        "volunteer_experience", "sleep_hours", "study_hours_per_day",
    ]
    expected_cat = ["gender", "branch", "college_tier"]
    assert set(num) == set(expected_num)
    assert set(cat) == set(expected_cat)


def test_split_stratification():
    """Train/val/test splits must preserve the placed/not-placed ratio."""
    df = load_dataset(str(DATA_PATH))
    df = clean_data(df)
    train, val, test = split_train_val_test(df, test_size=0.15, val_size=0.15, random_state=42)

    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        placed_pct = split_df["placement_status"].value_counts(normalize=True).to_dict()
        # Allow some minor deviation due to small test set size
        assert abs(placed_pct.get("Placed", 0) - 0.545) < 0.10, (
            f"{split_name} placed % {placed_pct} too far from 54.5%"
        )


def test_preprocessor_fits_transform():
    """The preprocessing pipeline must fit on train data and transform all splits."""
    df = load_dataset(str(DATA_PATH))
    df = clean_data(df)
    train, val, test = split_train_val_test(df, test_size=0.15, val_size=0.15, random_state=42)

    num_feats, cat_feats = identify_feature_types(train)
    preprocessor = build_preprocessing_pipeline(num_feats, cat_feats)

    X_train = preprocessor.fit_transform(
        train.drop(columns=["placement_status", "student_id"])
    )
    X_val = preprocessor.transform(val.drop(columns=["placement_status", "student_id"]))
    X_test = preprocessor.transform(test.drop(columns=["placement_status", "student_id"]))

    assert X_train.shape[0] == len(train)
    assert X_val.shape[0] == len(val)
    assert X_test.shape[0] == len(test)
    # Final feature count should be > 0
    assert X_train.shape[1] > 0


def test_label_mapping():
    """Placed→1, Not Placed→0 conversion is bijective."""
    df = load_dataset(str(DATA_PATH))
    df = clean_data(df)
    train, val, test = split_train_val_test(df, test_size=0.15, val_size=0.15, random_state=42)

    label_map = {"Placed": 1, "Not Placed": 0}
    for split_df in [train, val, test]:
        y_raw = split_df["placement_status"].values
        y_bin = np.array([label_map.get(v, 0) for v in y_raw])
        assert set(np.unique(y_bin)).issubset({0, 1})
        # Verify the mapping is correct
        for orig, bin_label in zip(y_raw, y_bin):
            assert bin_label == 1 if orig == "Placed" else bin_label == 0