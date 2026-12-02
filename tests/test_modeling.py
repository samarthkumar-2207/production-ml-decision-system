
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
