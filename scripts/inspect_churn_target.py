
from pathlib import Path

import pandas as pd

from production_ml_decision_system.feature_engineering import (
    build_feature_dataset,
    load_source_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"


def main() -> None:
    subscriptions, usage = load_source_data(DATA_DIRECTORY)

    featured = build_feature_dataset(
        subscriptions,
        usage,
    )

    print("\n=== TARGET DISTRIBUTION ===")

    counts = featured["churn_next_month"].value_counts().sort_index()

    print(f"Negative labels (0): {counts.get(0, 0):,}")
    print(f"Positive labels (1): {counts.get(1, 0):,}")

    print(
        "Overall churn rate:",
        f"{featured['churn_next_month'].mean() * 100:.2f}%",
    )

    print("\n=== TARGET BY SNAPSHOT MONTH ===")

    monthly = featured.groupby("snapshot_month")[
        "churn_next_month"
    ].agg(
        snapshots="count",
        churns="sum",
        churn_rate="mean",
    )

    monthly["churn_rate"] = (
        monthly["churn_rate"] * 100
    ).round(2)

    print(monthly.to_string())

    print("\n=== MODEL ELIGIBILITY ===")

    eligible = featured.loc[
        featured["has_current_usage"]
    ].copy()

    print(f"All snapshots: {len(featured):,}")
    print(f"Eligible snapshots: {len(eligible):,}")
    print(
        "Eligible positive labels:",
        int(eligible["churn_next_month"].sum()),
    )
    print(
        "Eligible churn rate:",
        f"{eligible['churn_next_month'].mean() * 100:.2f}%",
    )

    print("\n=== TARGET INTEGRITY ===")

    print(
        "Missing target labels:",
        featured["churn_next_month"].isna().sum(),
    )

    print(
        "Unexpected target values:",
        (~featured["churn_next_month"].isin([0, 1])).sum(),
    )


if __name__ == "__main__":
    main()
