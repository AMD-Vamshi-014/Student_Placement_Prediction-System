"""
Baseline and comparative model training for the Student Placement Prediction System.

This module:
1. Loads and cleans the dataset via ``src.data_loader``.
2. Builds a preprocessing pipeline (imputation + scaling + one-hot encoding).
3. Trains a Logistic Regression baseline with class balancing.
4. Compares Random Forest and Gradient Boosting classifiers.
5. Evaluates each model on a held-out test set using ROC AUC, PR AUC, F1, and accuracy.
6. Persists the winning model + preprocessing pipeline as ``models/placement_pipeline.pkl``.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc as pr_auc,
    f1_score,
    accuracy_score,
)
from sklearn.model_selection import cross_val_score

from src.data_loader import (
    load_dataset,
    clean_data,
    identify_feature_types,
    split_train_val_test,
    build_preprocessing_pipeline,
)

# -------------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------------
TARGET_COL = "placement_status"
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # relative to train+val (so final: ~65% train, 15% val, 15% test)

# -------------------------------------------------------------------------
# DATA LOADING & SPLITTING
# -------------------------------------------------------------------------
def load_and_split(data_path: str):
    """Load, clean, and stratify-split the dataset.

    Returns (X_train, X_val, X_test, y_train, y_val, y_test, preprocessor)
    where X_arrays are raw column lists (the preprocessor will transform them).
    """
    df = load_dataset(data_path)
    df = clean_data(df)

    train_df, val_df, test_df = split_train_val_test(
        df, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=RANDOM_STATE
    )

    num_feats, cat_feats = identify_feature_types(train_df)

    # Build preprocessing pipeline from training stats only
    preprocessor = build_preprocessing_pipeline(num_feats, cat_feats)

    # Fit on train, transform all splits
    X_train = preprocessor.fit_transform(train_df.drop(columns=[TARGET_COL, "student_id"]))
    X_val = preprocessor.transform(val_df.drop(columns=[TARGET_COL, "student_id"]))
    X_test = preprocessor.transform(test_df.drop(columns=[TARGET_COL, "student_id"]))

    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values

    # Convert labels to binary ints: Placed=1, Not Placed=0
    label_map = {"Placed": 1, "Not Placed": 0}
    y_train = np.array([label_map.get(v, 0) for v in y_train])
    y_val = np.array([label_map.get(v, 0) for v in y_val])
    y_test = np.array([label_map.get(v, 0) for v in y_test])

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        num_feats,
        cat_feats,
        preprocessor,
    )


# -------------------------------------------------------------------------
# MODEL TRAINING & EVALUATION
# -------------------------------------------------------------------------
def train_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train a L2-regularised Logistic Regression with balanced class weights."""
    clf = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    metrics = {}
    for name, X, y in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        proba = clf.predict_proba(X)[:, 1]
        pred = clf.predict(X)
        try:
            roc = roc_auc_score(y, proba)
        except Exception:
            roc = float("nan")
        precision, recall, _ = precision_recall_curve(y, proba)
        pr_auc_val = pr_auc(recall, precision) if len(precision) > 1 else float("nan")
        f1 = f1_score(y, pred, zero_division=0)
        acc = accuracy_score(y, pred)
        metrics[name] = {"roc_auc": roc, "pr_auc": pr_auc_val, "f1": f1, "accuracy": acc}

    return clf, metrics


def train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train a Random Forest classifier."""
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    metrics = {}
    for name, X, y in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        proba = clf.predict_proba(X)[:, 1]
        pred = clf.predict(X)
        try:
            roc = roc_auc_score(y, proba)
        except Exception:
            roc = float("nan")
        precision, recall, _ = precision_recall_curve(y, proba)
        pr_auc_val = pr_auc(recall, precision) if len(precision) > 1 else float("nan")
        f1 = f1_score(y, pred, zero_division=0)
        acc = accuracy_score(y, pred)
        metrics[name] = {"roc_auc": roc, "pr_auc": pr_auc_val, "f1": f1, "accuracy": acc}

    return clf, metrics


def train_gradient_boosting(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train a Gradient Boosting classifier."""
    clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)

    metrics = {}
    for name, X, y in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        proba = clf.predict_proba(X)[:, 1]
        pred = clf.predict(X)
        try:
            roc = roc_auc_score(y, proba)
        except Exception:
            roc = float("nan")
        precision, recall, _ = precision_recall_curve(y, proba)
        pr_auc_val = pr_auc(recall, precision) if len(precision) > 1 else float("nan")
        f1 = f1_score(y, pred, zero_division=0)
        acc = accuracy_score(y, pred)
        metrics[name] = {"roc_auc": roc, "pr_auc": pr_auc_val, "f1": f1, "accuracy": acc}

    return clf, metrics


def cross_validate_models(X_train, y_train, cv: int = 5):
    """Run 5-fold cross-validation on three models and report mean ROC AUC."""

    models = {
        "Logistic Regression": LogisticRegression(
            penalty="l2", C=1.0, solver="lbfgs", class_weight="balanced",
            max_iter=5000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None,
            min_samples_split=2, min_samples_leaf=1,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=3,
            subsample=0.8, random_state=RANDOM_STATE
        ),
    }

    results = {}
    for name, clf in models.items():
        scores = cross_val_score(clf, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1)
        results[name] = {"mean_roc_auc": scores.mean(), "std_roc_auc": scores.std(), "fold_scores": scores.tolist()}

    return results


# -------------------------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------------------------
def run_experiment(data_path: str):
    """Run the full training + evaluation experiment and persist the best model."""

    # Load and split
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        num_feats, cat_feats, preprocessor,
    ) = load_and_split(data_path)

    print(f"Feature counts — numeric: {len(num_feats)}, categorical: {len(cat_feats)}")
    print(f"Train shape: {X_train.shape}, test shape: {X_test.shape}")

    # Cross-validated comparison
    cv_results = cross_validate_models(X_train, y_train, cv=5)
    print("\n--- 5-fold CV (ROC AUC) ---")
    for name, info in cv_results.items():
        print(f"  {name}: mean = {info['mean_roc_auc']:.4f} (±{info['std_roc_auc']:.4f})")

    # Train each model and collect test metrics
    models = {}
    model_metrics = {}

    lr_clf, lr_metrics = train_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test)
    models["Logistic Regression"] = lr_clf
    model_metrics["Logistic Regression"] = lr_metrics
    print("\n--- Logistic Regression ---")
    for split_name, m in lr_metrics.items():
        print(f"  {split_name}: ROC AUC = {m['roc_auc']:.4f}, PR AUC = {m['pr_auc']:.4f}, F1 = {m['f1']:.4f}, Acc = {m['accuracy']:.4f}")

    rf_clf, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test)
    models["Random Forest"] = rf_clf
    model_metrics["Random Forest"] = rf_metrics
    print("\n--- Random Forest ---")
    for split_name, m in rf_metrics.items():
        print(f"  {split_name}: ROC AUC = {m['roc_auc']:.4f}, PR AUC = {m['pr_auc']:.4f}, F1 = {m['f1']:.4f}, Acc = {m['accuracy']:.4f}")

    gb_clf, gb_metrics = train_gradient_boosting(X_train, y_train, X_val, y_val, X_test, y_test)
    models["Gradient Boosting"] = gb_clf
    model_metrics["Gradient Boosting"] = gb_metrics
    print("\n--- Gradient Boosting ---")
    for split_name, m in gb_metrics.items():
        print(f"  {split_name}: ROC AUC = {m['roc_auc']:.4f}, PR AUC = {m['pr_auc']:.4f}, F1 = {m['f1']:.4f}, Acc = {m['accuracy']:.4f}")

    # Select best model by test ROC AUC
    best_name = max(
        model_metrics,
        key=lambda k: model_metrics[k]["test"]["roc_auc"],
    )
    best_clf = models[best_name]
    best_metrics = model_metrics[best_name]

    print(f"\n*** Best model: {best_name} (test ROC AUC = {best_metrics['test']['roc_auc']:.4f}) ***")

    # Persist the pipeline (preprocessor + best classifier)
    output_path = Path("models/placement_pipeline.pkl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"preprocessor": preprocessor, "classifier": best_clf},
        str(output_path),
    )
    print(f"Pipeline saved to {output_path}")

    # Also persist feature names for the UI step
    # OneHotEncoder may have produced many columns; we save the feature names
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = ohe.get_feature_names_out(cat_feats)
    all_feature_names = num_feats + list(cat_feature_names)

    features_path = Path("models/features.txt")
    features_path.parent.mkdir(parents=True, exist_ok=True)
    features_path.write_text("\n".join(all_feature_names))
    print(f"Feature names saved to {features_path}")

    return best_clf, preprocessor, best_metrics


if __name__ == "__main__":
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/student_placement_prediction_dataset_2026.csv"
    run_experiment(data_path)