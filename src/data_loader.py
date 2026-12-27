"""
Reproducible data loading, cleaning, and feature engineering for the
Student Placement Prediction System.

Dataset: student_placement_prediction_dataset_2026.csv
- 100k rows × 26 columns
- No missing values, no duplicates
- Target: placement_status (Placed / Not Placed)
- Output: salary_package_lpa (continuous, in lakhs)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
TARGET_COL = "placement_status"
OUTPUT_COL = "salary_package_lpa"
ID_COL = "student_id"

# Features are either numeric or categorical by name.
# We identify them automatically based on dtype after loading.
# Known categoricals that should be one-hot encoded:
CATEGORICAL_VARS = ["gender", "branch", "college_tier"]
# Everything else numeric (including the scores, counts, hours, etc.)
NUMERIC_VARS = [
    "age",
    "cgpa",
    "internships_count",
    "projects_count",
    "certifications_count",
    "coding_skill_score",
    "aptitude_score",
    "communication_skill_score",
    "logical_reasoning_score",
    "hackathons_participated",
    "github_repos",
    "linkedin_connections",
    "mock_interview_score",
    "attendance_percentage",
    "backlogs",
    "extracurricular_score",
    "leadership_score",
    "volunteer_experience",
    "sleep_hours",
    "study_hours_per_day",
]


def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV dataset.

    Parameters
    ----------
    path : str
        Path to ``student_placement_prediction_dataset_2026.csv``.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all 100 000 rows and 26 columns.
    """
    df = pd.read_csv(path)
    assert df.shape == (100_000, 26), f"Unexpected shape: {df.shape}"
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and type-cast the raw dataframe.

    - Converts ``gender`` to categorical {Male, Female}.
    - Converts ``branch`` to lowercase stripped strings.
    - Converts ``college_tier`` to int (1/2/3).
    - Ensures numeric columns are float64 where appropriate.
    - Returns a *copy* — the original dataframe is not modified.
    """
    df = df.copy()

    # gender → categorical
    df["gender"] = df["gender"].astype(str).str.strip().str.title()

    # branch → lowercase, stripped
    df["branch"] = df["branch"].astype(str).str.strip().str.lower()

    # college_tier → ordinal int (1, 2, 3)
    tier_map = {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3}
    df["college_tier"] = df["college_tier"].map(tier_map).astype(int)

    # Ensure all numeric vars are float64 (catches any object residuals)
    for col in NUMERIC_VARS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    return df


def identify_feature_types(df: pd.DataFrame):
    """Return (numeric_cols, categorical_cols) lists for the current df.

    Uses the module-level ``NUMERIC_VARS`` and ``CATEGORICAL_VARS`` lists,
    intersected with the actual columns present in ``df``.
    """
    num = [c for c in NUMERIC_VARS if c in df.columns]
    cat = [c for c in CATEGORICAL_VARS if c in df.columns]
    return num, cat


def split_train_val_test(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
):
    """Stratified split into train / validation / test sets.

    Stratify on ``placement_status`` so the placed / not-placed ratio is
    preserved in every split.

    Returns
    -------
    (train_df, val_df, test_df) — three DataFrames.
    """
    # First split: train+val | test
    stratify_full = df[TARGET_COL]
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=stratify_full,
        random_state=random_state,
    )

    # Second split: train | val
    # Relative val size = val_size / (1 - test_size) so the final proportions
    # are approximately: train = 1 - test_size - val_size, val = val_size, test = test_size
    stratify_partial = train_val_df[TARGET_COL]
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size / (1.0 - test_size),
        stratify=stratify_partial,
        random_state=random_state,
    )

    return train_df, val_df, test_df


def build_preprocessing_pipeline(num_features, cat_features):
    """Build a sklearn ColumnTransformer that:

    1. Imputes missing values (median for numeric, most_frequent for categorical)
    2. Scales numeric features with StandardScaler
    3. One-hot encodes categorical features

    Returns the ColumnTransformer instance.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ]
    )

    return preprocessor


# -------------------------------------------------------------------------
# Quick sanity-check when run standalone
# -------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/student_placement_prediction_dataset_2026.csv")
    if not data_path.exists():
        print(f"Dataset not found at {data_path}", file=sys.stderr)
        sys.exit(1)

    df = load_dataset(str(data_path))
    df = clean_data(df)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("\nClass balance:\n", df[TARGET_COL].value_counts(dropna=False))
    print("\nFeature types — numeric:", len(identify_feature_types(df)[0]), "categorical:", len(identify_feature_types(df)[1]))