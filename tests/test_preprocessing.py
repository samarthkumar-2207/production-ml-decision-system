import numpy as np
import pandas as pd

from production_ml_decision_system.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    build_preprocessor,
)


def create_sample_data():
    data = {
        feature: [1.0, 2.0, 3.0]
        for feature in NUMERICAL_FEATURES
    }

    data.update({
        feature: ["A", "B", "A"]
        for feature in CATEGORICAL_FEATURES
    })

    data.update({
        feature: [0, 1, 0]
        for feature in BINARY_FEATURES
    })

    return pd.DataFrame(data)


def test_feature_contract_has_20_features():
    assert len(NUMERICAL_FEATURES) == 14
    assert len(CATEGORICAL_FEATURES) == 5
    assert len(BINARY_FEATURES) == 1

    assert (
        len(NUMERICAL_FEATURES)
        + len(CATEGORICAL_FEATURES)
        + len(BINARY_FEATURES)
        == 20
    )


def test_preprocessor_transforms_data():
    data = create_sample_data()

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(data)

    assert transformed.shape[0] == 3
    assert transformed.shape[1] > 20


def test_preprocessor_handles_missing_values():
    data = create_sample_data()

    data.loc[0, "monthly_price"] = np.nan
    data.loc[1, "plan_type"] = np.nan

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(data)

    assert not np.isnan(transformed).any()


def test_preprocessor_handles_unknown_categories():
    train_data = create_sample_data()
    test_data = create_sample_data()

    test_data.loc[0, "plan_type"] = "UNSEEN_PLAN"

    preprocessor = build_preprocessor()
    preprocessor.fit(train_data)

    transformed = preprocessor.transform(test_data)

    assert transformed.shape[0] == 3


def test_preprocessor_drops_extra_columns():
    data = create_sample_data()

    data["customer_id"] = [101, 102, 103]
    data["churn_next_month"] = [0, 1, 0]

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(data)

    assert transformed.shape[1] > 0
