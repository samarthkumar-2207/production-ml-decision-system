
from pathlib import Path

from production_ml_decision_system.feature_engineering import (
    build_feature_dataset,
    load_source_data,
)
from production_ml_decision_system.data_splitting import split_by_time
from production_ml_decision_system.modeling import prepare_model_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"


def inspect_partition(name, X, y):
    print(f"\n=== {name.upper()} ===")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target rows: {len(y):,}")
    print(f"Negative labels: {(y == 0).sum():,}")
    print(f"Positive labels: {(y == 1).sum():,}")
    print(f"Churn rate: {y.mean() * 100:.2f}%")



def inspect_categorical_values(dataset):
    categorical_columns = [
        "plan_type",
        "plan_tier",
        "acquisition_channel",
        "primary_device",
        "age_group",
    ]

    print("\n=== CATEGORICAL VALUE AUDIT ===")

    for column in categorical_columns:
        print(f"\n{column}:")
        print(dataset[column].value_counts(dropna=False).to_string())



def main():
    subscriptions, usage = load_source_data(DATA_DIRECTORY)

    featured = build_feature_dataset(subscriptions, usage)

    inspect_categorical_values(featured)

    train, validation, test = split_by_time(featured)

    model_data = prepare_model_data(train, validation, test)

    inspect_partition(
        "Training",
        model_data["X_train"],
        model_data["y_train"],
    )
    inspect_partition(
        "Validation",
        model_data["X_val"],
        model_data["y_val"],
    )
    inspect_partition(
        "Test",
        model_data["X_test"],
        model_data["y_test"],
    )

    print("\n=== PREPROCESSING INFORMATION ===")

    preprocessor = model_data["preprocessor"]

    print("Input features:", preprocessor.n_features_in_)

    feature_names = preprocessor.get_feature_names_out()

    print("Output features:", len(feature_names))

    print("\nTransformed feature names:")
    for name in feature_names:
        print(name)


if __name__ == "__main__":
    main()
