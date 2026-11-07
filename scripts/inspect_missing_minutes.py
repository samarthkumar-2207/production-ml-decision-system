
from pathlib import Path

import pandas as pd


def main() -> None:
    # Load the raw usage dataset.
    usage_path = Path("data/raw/usage.csv")
    usage = pd.read_csv(usage_path)

    print("Original usage rows:", len(usage))

    # Remove verified identical duplicate customer-month records
    # in memory only. The raw CSV is not modified.
    usage = usage.drop_duplicates(
        subset=["customer_id", "month"],
        keep="first",
    )

    print("Unique customer-month records:", len(usage))

    # Calculate missing-value statistics.
    missing_mask = usage["minutes_active"].isna()
    missing_count = int(missing_mask.sum())

    missing_percentage = (
        missing_count / len(usage)
    ) * 100

    print("\nMissing active-minutes values:", missing_count)
    print(f"Missing percentage: {missing_percentage:.2f}%")

    # Investigate missing values by month.
    monthly_missing = (
        usage.assign(minutes_missing=missing_mask)
        .groupby("month")["minutes_missing"]
        .sum()
        .sort_index()
    )

    print("\nMissing values by month:")
    print(monthly_missing.to_string())

    # Compare missing minutes with zero workouts.
    missing_vs_workouts = pd.crosstab(
        missing_mask,
        usage["workouts_completed"].eq(0),
    )

    print("\nMissing minutes vs. zero workouts:")
    print(missing_vs_workouts.to_string())

    # Count unique affected customers.
    affected_customers = usage.loc[
        missing_mask,
        "customer_id",
    ].nunique()

    print("\nUnique affected customers:", affected_customers)

    # Display a sample of affected records.
    print("\nFirst 10 records with missing minutes:")

    print(
        usage.loc[
            missing_mask,
            [
                "customer_id",
                "month",
                "workouts_completed",
                "minutes_active",
                "classes_booked",
                "support_tickets",
            ],
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
