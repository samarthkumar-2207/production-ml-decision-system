
from pathlib import Path

import pandas as pd

from production_ml_decision_system.feature_engineering import (
    build_feature_dataset,
    load_source_data,
)
from production_ml_decision_system.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"


def main() -> None:
    # Load and validate the original datasets.
    subscriptions, usage = load_source_data(DATA_DIRECTORY)

    # Build the complete customer-month feature dataset.
    featured = build_feature_dataset(
        subscriptions,
        usage,
    )

    # Collect the 20 expected model features.
    expected_features = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + BINARY_FEATURES
    )

    missing_columns = [
        column
        for column in expected_features
        if column not in featured.columns
    ]

    available_features = [
        column
        for column in expected_features
        if column in featured.columns
    ]

    # Dataset overview.
    print("\n=== DATASET OVERVIEW ===")
    print(f"Subscription rows: {len(subscriptions):,}")
    print(f"Raw usage rows: {len(usage):,}")
    print(f"Generated snapshots: {len(featured):,}")
    print(
        "Unique customers:",
        featured["customer_id"].nunique(),
    )
    print(
        "Snapshot months:",
        featured["snapshot_month"].min(),
        "to",
        featured["snapshot_month"].max(),
    )

    # Snapshot uniqueness.
    duplicate_snapshots = featured.duplicated(
        subset=["customer_id", "snapshot_month"]
    ).sum()

    print("\n=== SNAPSHOT INTEGRITY ===")
    print(f"Duplicate customer-month snapshots: {duplicate_snapshots:,}")

    # Usage record coverage.
    print("\n=== USAGE COVERAGE ===")

    for column in (
        "has_current_usage",
        "has_usage_m1",
        "has_usage_m2",
    ):
        count = int(featured[column].sum())
        percentage = count / len(featured) * 100

        print(
            f"{column}: "
            f"{count:,} ({percentage:.2f}%)"
        )

    # Model feature contract.
    print("\n=== MODEL FEATURE CONTRACT ===")
    print(f"Expected features: {len(expected_features)}")
    print(f"Available features: {len(available_features)}")
    print(f"Missing feature columns: {missing_columns}")

    # Missing values in model features.
    print("\n=== FEATURE MISSINGNESS ===")

    missing_counts = featured[available_features].isna().sum()

    missing_report = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_percentage": (
            missing_counts / len(featured) * 100
        ).round(2),
    })

    print(
        missing_report.sort_values(
            "missing_count",
            ascending=False,
        ).to_string()
    )


if __name__ == "__main__":
    main()
