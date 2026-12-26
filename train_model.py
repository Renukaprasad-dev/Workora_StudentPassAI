"""Training, evaluation, and reusable inference utilities for StudentPass AI.

Preserves the Workora Task 3 methodology:
- Binary target: Pass (final_score >= 40) vs Fail (final_score < 40)
- 80/20 stratified train/test split with random_state=42
- Pipeline: SimpleImputer(strategy="median") -> StandardScaler() -> LogisticRegression(max_iter=1000)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "ml_student_scores_v1.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "model.joblib"
DEFAULT_INFO_PATH = BASE_DIR / "model_info.json"

FEATURES = [
    "study_hours_per_week",
    "attendance_pct",
    "sleep_hours",
    "practice_tests_taken",
    "previous_score",
]
TARGET_COLUMN = "final_score"
PASS_THRESHOLD = 40.0
TEST_SIZE = 0.2
RANDOM_STATE = 42

FEATURE_METADATA = {
    "study_hours_per_week": {
        "label": "Study Hours per Week",
        "unit": "hours",
        "description": "Average hours spent studying each week.",
    },
    "attendance_pct": {
        "label": "Attendance Percentage",
        "unit": "%",
        "description": "Percentage of classes attended.",
    },
    "sleep_hours": {
        "label": "Sleep Hours per Night",
        "unit": "hours",
        "description": "Average hours of sleep per night.",
    },
    "practice_tests_taken": {
        "label": "Practice Tests Taken",
        "unit": "tests",
        "description": "Number of practice tests completed.",
    },
    "previous_score": {
        "label": "Previous Exam Score",
        "unit": "points",
        "description": "Most recent prior exam score (0-100).",
    },
}


def load_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the student scores CSV and verify required columns exist."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {path}. "
            "Place ml_student_scores_v1.csv in the project root."
        )

    df = pd.read_csv(path)
    required_columns = set(FEATURES + [TARGET_COLUMN])
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    return df


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select the five modeling features and build the binary pass/fail target.

    Target encoding:
        1 = Pass (final_score >= 40)
        0 = Fail (final_score < 40)
    """
    X = df[FEATURES].copy()
    y = (df[TARGET_COLUMN] >= PASS_THRESHOLD).astype(int)
    return X, y


def build_pipeline() -> Pipeline:
    """Construct the scikit-learn preprocessing and Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize shape, missing values, duplicates, class balance, and numeric ranges."""
    y = (df[TARGET_COLUMN] >= PASS_THRESHOLD).astype(int)
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "class_balance": {
            "pass_count": int((y == 1).sum()),
            "fail_count": int((y == 0).sum()),
            "pass_rate": round(float((y == 1).mean()), 4),
            "fail_rate": round(float((y == 0).mean()), 4),
        },
        "numeric_ranges": {
            col: {
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "median": round(float(df[col].median()), 2),
                "mean": round(float(df[col].mean()), 2),
            }
            for col in FEATURES + [TARGET_COLUMN]
        },
    }


def train_and_save(
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    info_path: Path | str = DEFAULT_INFO_PATH,
) -> dict[str, Any]:
    """Train the pipeline, compute real test metrics, and save artifacts."""
    df = load_dataset(csv_path)
    dataset_summary = inspect_dataset(df)
    X, y = prepare_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Majority-class baseline using training set majority class
    majority_class = int(y_train.mode().iloc[0])
    y_baseline = np.full_like(y_test, fill_value=majority_class)
    baseline_accuracy = float(accuracy_score(y_test, y_baseline))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        zero_division=0,
    )

    imputer: SimpleImputer = pipeline.named_steps["imputer"]
    lr_model: LogisticRegression = pipeline.named_steps["model"]

    input_ranges = {}
    median_values = {}
    for idx, col in enumerate(FEATURES):
        input_ranges[col] = {
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
            "train_min": round(float(X_train[col].min()), 2),
            "train_max": round(float(X_train[col].max()), 2),
        }
        median_values[col] = round(float(imputer.statistics_[idx]), 4)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_fail": round(
            float(precision_score(y_test, y_pred, pos_label=0, zero_division=0)), 4
        ),
        "recall_fail": round(
            float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)), 4
        ),
        "f1_fail": round(
            float(f1_score(y_test, y_pred, pos_label=0, zero_division=0)), 4
        ),
        "precision_pass": round(
            float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "recall_pass": round(
            float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "f1_pass": round(
            float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "majority_baseline_accuracy": round(baseline_accuracy, 4),
        "majority_class": "Pass" if majority_class == 1 else "Fail",
        "confusion_matrix": {
            "labels": ["Fail (0)", "Pass (1)"],
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
            "tn_fail_correct": int(cm[0, 0]),
            "fp_fail_predicted_pass": int(cm[0, 1]),
            "fn_pass_predicted_fail": int(cm[1, 0]),
            "tp_pass_correct": int(cm[1, 1]),
        },
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }

    coefficients = {
        col: round(float(coef), 4)
        for col, coef in zip(FEATURES, lr_model.coef_[0])
    }

    model_info: dict[str, Any] = {
        "model_name": "StudentPass AI — Logistic Regression Pipeline",
        "model_type": "Pipeline(SimpleImputer(median) -> StandardScaler -> LogisticRegression)",
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": Path(csv_path).name,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "target_definition": {
            "source_column": TARGET_COLUMN,
            "pass_rule": f"{TARGET_COLUMN} >= {int(PASS_THRESHOLD)}",
            "fail_rule": f"{TARGET_COLUMN} < {int(PASS_THRESHOLD)}",
            "positive_class": "1 = Pass",
            "negative_class": "0 = Fail",
        },
        "training_config": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "imputer_strategy": "median",
            "scaler": "StandardScaler",
            "classifier": "LogisticRegression(max_iter=1000)",
        },
        "feature_names": FEATURES,
        "feature_metadata": FEATURE_METADATA,
        "input_ranges": input_ranges,
        "median_values": median_values,
        "model_coefficients": coefficients,
        "model_intercept": round(float(lr_model.intercept_[0]), 4),
        "dataset_summary": dataset_summary,
        "metrics": metrics,
        "disclaimer": (
            "This application is an educational demonstration trained on synthetic "
            "student data. It is not validated for real-world academic decisions. "
            "Never use its predictions to punish students, deny opportunities, "
            "determine admissions or replace human judgement."
        ),
    }

    model_out = Path(model_path)
    info_out = Path(info_path)
    joblib.dump(pipeline, model_out)
    info_out.write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    return model_info


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved scikit-learn pipeline from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found: {path}. Run `python train_model.py` first."
        )
    return joblib.load(path)


def load_model_info(info_path: Path | str = DEFAULT_INFO_PATH) -> dict[str, Any]:
    """Load model metadata and evaluation metrics from model_info.json."""
    path = Path(info_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {path}. Run `python train_model.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def validate_inputs(
    inputs: dict[str, Any],
    model_info: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Validate student input values against feature names and sensible bounds."""
    errors: list[str] = []
    if not isinstance(inputs, dict):
        return False, ["Inputs must be provided as a dictionary."]

    ranges = model_info.get("input_ranges", {}) if model_info else {}

    for feature in FEATURES:
        if feature not in inputs:
            errors.append(f"Missing required feature: {feature}.")
            continue

        value = inputs[feature]
        if value is None or isinstance(value, bool):
            errors.append(f"Invalid value for {feature}: must be a number.")
            continue

        try:
            num = float(value)
        except (TypeError, ValueError):
            errors.append(f"Invalid value for {feature}: must be a number.")
            continue

        if np.isnan(num) or np.isinf(num):
            errors.append(f"Invalid value for {feature}: cannot be NaN or infinite.")
            continue

        if feature == "attendance_pct" and not (0.0 <= num <= 100.0):
            errors.append("Attendance percentage must be between 0 and 100.")
        elif feature == "previous_score" and not (0.0 <= num <= 100.0):
            errors.append("Previous exam score must be between 0 and 100.")
        elif num < 0.0:
            errors.append(f"{feature} cannot be negative.")
        elif feature in ranges:
            low = float(ranges[feature]["min"])
            high = float(ranges[feature]["max"])
            if not (low <= num <= high):
                errors.append(
                    f"{feature} ({num}) is outside the dataset range [{low}, {high}]."
                )

    return len(errors) == 0, errors


def interpret_pass_probability(pass_prob: float) -> tuple[str, str]:
    """Translate a passing probability into a clear, beginner-friendly risk tier."""
    if pass_prob >= 0.80:
        return (
            "Low Risk (Likely to Pass)",
            "Based on the synthetic training patterns, this profile shows a strong "
            "likelihood of passing. Keep maintaining consistent study and attendance habits.",
        )
    if pass_prob >= 0.50:
        return (
            "Moderate Risk (Borderline Pass)",
            "The model leans toward a pass, but with meaningful uncertainty. "
            "Targeted review, attendance, and additional practice could improve confidence.",
        )
    return (
        "Higher Risk (Likely to Fail)",
        "The model estimates a higher risk of falling below the passing threshold (40). "
        "This is only a rough educational signal—seek human guidance and supportive study planning.",
    )


def predict_student(
    inputs: dict[str, Any],
    model: Pipeline,
    model_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate inputs and return pass/fail probabilities and interpretation."""
    is_valid, errors = validate_inputs(inputs, model_info=model_info)
    if not is_valid:
        raise ValueError("Invalid input(s): " + " ".join(errors))

    row = pd.DataFrame([{col: float(inputs[col]) for col in FEATURES}], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    fail_prob = float(probs[0])
    pass_prob = float(probs[1])
    pred_class = int(pass_prob >= 0.5)
    risk_level, interpretation = interpret_pass_probability(pass_prob)

    return {
        "pass_probability": pass_prob,
        "fail_probability": fail_prob,
        "predicted_class": pred_class,
        "predicted_label": "Pass" if pred_class == 1 else "Fail",
        "risk_level": risk_level,
        "interpretation": interpretation,
    }


def main() -> None:
    """Run training from the command line and print actual evaluation metrics."""
    print("Training StudentPass AI Logistic Regression pipeline...")
    info = train_and_save()
    ds = info["dataset_summary"]
    m = info["metrics"]

    print(f"\nDataset: {info['dataset_file']} ({ds['rows']} rows, {len(FEATURES)} features)")
    print(f"Duplicates: {ds['duplicate_rows']}")
    print(f"Class balance: {ds['class_balance']['pass_count']} Pass / {ds['class_balance']['fail_count']} Fail")
    print(f"Train/Test split: {info['train_size']} / {info['test_size']} (stratified, random_state={RANDOM_STATE})")
    print(f"scikit-learn version: {info['sklearn_version']}")
    print("\n--- Test Set Metrics ---")
    print(f"Accuracy:                   {m['accuracy']:.4f}")
    print(f"Majority Baseline Accuracy: {m['majority_baseline_accuracy']:.4f}")
    print(f"Precision (Fail = 0):       {m['precision_fail']:.4f}")
    print(f"Recall    (Fail = 0):       {m['recall_fail']:.4f}")
    print(f"F1 Score  (Fail = 0):       {m['f1_fail']:.4f}")
    print(f"F1 Score  (Pass = 1):       {m['f1_pass']:.4f}")
    print(f"F1 Score  (Weighted):       {m['f1_weighted']:.4f}")
    print(f"ROC-AUC:                    {m['roc_auc']:.4f}")
    print("\nConfusion Matrix [rows=actual (Fail, Pass), cols=predicted (Fail, Pass)]:")
    for row in m["confusion_matrix"]["matrix"]:
        print(f"  {row}")
    print("\nClassification Report:")
    print(m["classification_report_text"])
    print(f"Saved model:    {DEFAULT_MODEL_PATH.name}")
    print(f"Saved metadata: {DEFAULT_INFO_PATH.name}")


if __name__ == "__main__":
    main()
