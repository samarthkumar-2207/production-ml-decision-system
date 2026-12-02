
from pathlib import Path

from production_ml_decision_system.feature_engineering import (
    build_feature_dataset,
    load_source_data,
)
from production_ml_decision_system.data_splitting import split_by_time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"


def inspect_split(name, dataset):
    print(f"\n=== {name.upper()} ===")
    print(f"Rows: {len(dataset):,}")
    print(f"Churn cases: {dataset['churn_next_month'].sum():,}")
    print(
        "Churn rate:",
        f"{dataset['churn_next_month'].mean() * 100:.2f}%",
    )
    print(
        "Period:",
        f"{dataset['snapshot_month'].min()} to "
        f"{dataset['snapshot_month'].max()}",
    )


def main():
    subscriptions, usage = load_source_data(DATA_DIRECTORY)

    featured = build_feature_dataset(subscriptions, usage)

    train, validation, test = split_by_time(featured)

    inspect_split("Training", train)
    inspect_split("Validation", validation)
    inspect_split("Test", test)

    print("\n=== SPLIT INTEGRITY ===")
    print(f"Total eligible snapshots: {len(train) + len(validation) + len(test):,}")
    print(f"Expected eligible snapshots: {featured['has_current_usage'].sum():,}")

    total_churns = (
        train["churn_next_month"].sum()
        + validation["churn_next_month"].sum()
        + test["churn_next_month"].sum()
    )

    print(f"Total churn cases across splits: {total_churns:,}")
    print(f"Expected churn cases: {featured.loc[featured['has_current_usage'], 'churn_next_month'].sum():,}")


if __name__ == "__main__":
    main()
