"""Automated tests for the StudentPass AI training and inference workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from train_model import (
    DEFAULT_DATASET_PATH,
    DEFAULT_INFO_PATH,
    DEFAULT_MODEL_PATH,
    FEATURES,
    PASS_THRESHOLD,
    load_dataset,
    load_model,
    load_model_info,
    predict_student,
    prepare_features_and_target,
    train_and_save,
    validate_inputs,
)


def test_dataset_loading_and_shape():
    df = load_dataset(DEFAULT_DATASET_PATH)
    assert len(df) == 400
    for col in FEATURES + ["student_id", "final_score"]:
        assert col in df.columns


def test_feature_selection_and_target_generation():
    df = load_dataset(DEFAULT_DATASET_PATH)
    X, y = prepare_features_and_target(df)

    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == len(df)
    assert set(y.unique()).issubset({0, 1})
    expected_pass = (df["final_score"] >= PASS_THRESHOLD).sum()
    assert int(y.sum()) == int(expected_pass)


def test_model_training_and_artifacts(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    info_path = tmp_path / "model_info.json"

    info = train_and_save(
        csv_path=DEFAULT_DATASET_PATH,
        model_path=model_path,
        info_path=info_path,
    )

    assert model_path.exists()
    assert info_path.exists()
    assert info["dataset_size"] == 400
    assert info["train_size"] == 320
    assert info["test_size"] == 80
    assert info["feature_names"] == FEATURES

    metrics = info["metrics"]
    for key in ("accuracy", "precision_fail", "recall_fail", "f1_fail", "f1_pass", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0


def test_saved_model_and_metadata_consistency():
    assert DEFAULT_MODEL_PATH.exists(), "Run `python train_model.py` before testing."
    assert DEFAULT_INFO_PATH.exists(), "Run `python train_model.py` before testing."

    model = load_model(DEFAULT_MODEL_PATH)
    info = load_model_info(DEFAULT_INFO_PATH)

    assert list(model.named_steps.keys()) == ["imputer", "scaler", "model"]
    assert info["feature_names"] == FEATURES
    assert info["train_size"] + info["test_size"] == info["dataset_size"]

    cm = info["metrics"]["confusion_matrix"]["matrix"]
    total_test = sum(sum(row) for row in cm)
    assert total_test == info["test_size"]


def test_prediction_output_and_probability_range():
    model = load_model(DEFAULT_MODEL_PATH)
    info = load_model_info(DEFAULT_INFO_PATH)

    sample = {col: info["median_values"][col] for col in FEATURES}
    result = predict_student(sample, model, info)

    assert 0.0 <= result["pass_probability"] <= 1.0
    assert 0.0 <= result["fail_probability"] <= 1.0
    assert pytest.approx(result["pass_probability"] + result["fail_probability"], abs=1e-6) == 1.0
    assert result["predicted_class"] in (0, 1)
    assert result["predicted_label"] in ("Pass", "Fail")
    assert isinstance(result["risk_level"], str) and len(result["risk_level"]) > 0
    assert isinstance(result["interpretation"], str) and len(result["interpretation"]) > 0


def test_input_validation_rejects_bad_inputs():
    info = load_model_info(DEFAULT_INFO_PATH)

    # Missing feature
    incomplete = {col: info["median_values"][col] for col in FEATURES[:-1]}
    ok, errors = validate_inputs(incomplete, info)
    assert not ok
    assert any("Missing required feature" in e for e in errors)

    # Out-of-range percentage
    bad_attendance = {col: info["median_values"][col] for col in FEATURES}
    bad_attendance["attendance_pct"] = 120
    ok, errors = validate_inputs(bad_attendance, info)
    assert not ok
    assert any("Attendance percentage" in e for e in errors)

    # Non-numeric value
    bad_type = {col: info["median_values"][col] for col in FEATURES}
    bad_type["study_hours_per_week"] = "abc"
    ok, errors = validate_inputs(bad_type, info)
    assert not ok
    assert any("must be a number" in e for e in errors)
