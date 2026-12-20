import numpy as np
import pandas as pd
import pytest

from production_ml_decision_system.modeling import (
    FEATURE_COLUMNS,
    prepare_model_data,
    separate_features_target,
    build_logistic_regression_pipeline,
    evaluate_classifier,
)



def make_dataset(rows=6):
    data = {}

    numerical_features = [
        column for column in FEATURE_COLUMNS
        if column not in [
            "plan_type",
            "plan_tier",
            "acquisition_channel",
            "primary_device",
            "age_group",
            "minutes_active_current_missing",
        ]
    ]

    categorical_features = [
        "plan_type",
        "plan_tier",
        "acquisition_channel",
        "primary_device",
        "age_group",
    ]

    for column in numerical_features:
        data[column] = list(range(1, rows + 1))

    for column in categorical_features:
        data[column] = ["basic"] * rows

    data["minutes_active_current_missing"] = [0] * rows
    data["churn_next_month"] = [0, 1] * (rows // 2)

    return pd.DataFrame(data)


def test_separate_features_target():
    dataset = make_dataset()

    X, y = separate_features_target(dataset)

    assert list(X.columns) == FEATURE_COLUMNS
    assert "churn_next_month" not in X.columns
    assert len(X) == len(y)


def test_separate_features_target_rejects_invalid_labels():
    dataset = make_dataset()
    dataset.loc[0, "churn_next_month"] = 2

    with pytest.raises(ValueError, match="only 0 and 1"):
        separate_features_target(dataset)


def test_separate_features_target_rejects_missing_labels():
    dataset = make_dataset()
    dataset.loc[0, "churn_next_month"] = None

    with pytest.raises(ValueError, match="missing values"):
        separate_features_target(dataset)


def test_prepare_model_data_transforms_all_splits():
    train = make_dataset(4)
    validation = make_dataset(2)
    test = make_dataset(2)

    validation.loc[:, "plan_type"] = "unseen_plan"

    result = prepare_model_data(train, validation, test)

    assert result["X_train"].shape[0] == 4
    assert result["X_val"].shape[0] == 2
    assert result["X_test"].shape[0] == 2

    assert len(result["y_train"]) == 4
    assert len(result["y_val"]) == 2
    assert len(result["y_test"]) == 2

    assert result["X_train"].shape[1] == result["X_val"].shape[1]
    assert result["X_train"].shape[1] == result["X_test"].shape[1]



def test_logistic_regression_pipeline_and_evaluation():
    train = make_dataset(20)
    validation = make_dataset(8)

    # Give validation a category not seen during training.
    validation["plan_type"] = "unseen_plan"

    X_train, y_train = separate_features_target(train)
    X_val, y_val = separate_features_target(validation)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    metrics = evaluate_classifier(model, X_val, y_val)

    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1

    assert (
        metrics["true_negatives"]
        + metrics["false_positives"]
        + metrics["false_negatives"]
        + metrics["true_positives"]
    ) == len(validation)

def test_evaluate_classifier_rejects_single_class_labels():
    train = make_dataset(20)

    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val = X_train.iloc[:4]
    y_val = pd.Series([0, 0, 0, 0])

    with pytest.raises(ValueError, match="both classes"):
        evaluate_classifier(model, X_val, y_val)


def test_evaluate_classifier_rejects_missing_target_values():
    train = make_dataset(20)
    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val = X_train.iloc[:4]
    y_val = pd.Series([0, 1, np.nan, 1])

    with pytest.raises(ValueError, match="missing values"):
        evaluate_classifier(model, X_val, y_val)


def test_evaluate_classifier_rejects_invalid_target_values():
    train = make_dataset(20)
    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val = X_train.iloc[:4]
    y_val = pd.Series([0, 1, 2, 1])

    with pytest.raises(ValueError, match="only 0 and 1"):
        evaluate_classifier(model, X_val, y_val)


def test_evaluate_classifier_rejects_mismatched_lengths():
    train = make_dataset(20)

    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val = X_train.iloc[:4]
    y_val = pd.Series([0, 1, 0])

    with pytest.raises(ValueError, match="same number of rows"):
        evaluate_classifier(model, X_val, y_val)

def test_evaluate_classifier_rejects_empty_data():
    train = make_dataset(20)

    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val = X_train.iloc[:0]
    y_val = y_train.iloc[:0]

    with pytest.raises(ValueError, match="empty"):
        evaluate_classifier(model, X_val, y_val)

def test_evaluate_classifier_uses_probability_for_class_one():
    class MockModel:
        classes_ = [1, 0]

        def predict_proba(self, X):
          return np.array([
        [0.1, 0.9],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.9, 0.1],
    ])

    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])

    metrics = evaluate_classifier(
        MockModel(),
        X,
        y,
        threshold=0.5,
    )

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0

@pytest.mark.parametrize("threshold", [0, 1])
def test_evaluate_classifier_accepts_boundary_thresholds(threshold):
    train = make_dataset(20)

    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val, y_val = separate_features_target(make_dataset(8))

    metrics = evaluate_classifier(
        model,
        X_val,
        y_val,
        threshold=threshold,
    )

    assert metrics["threshold"] == threshold


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, "invalid", True, False]
)
def test_evaluate_classifier_rejects_invalid_thresholds(threshold):
    train = make_dataset(20)

    X_train, y_train = separate_features_target(train)

    model = build_logistic_regression_pipeline()
    model.fit(X_train, y_train)

    X_val, y_val = separate_features_target(make_dataset(8))

    with pytest.raises(ValueError, match="Threshold"):
        evaluate_classifier(
            model,
            X_val,
            y_val,
            threshold=threshold,
        )