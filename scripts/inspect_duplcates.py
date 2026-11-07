from pathlib import Path

import pandas as pd


def main() -> None:
    # 1. Locate and load the raw usage data.
    usage_path = Path("data/raw/usage.csv")
    usage = pd.read_csv(usage_path)

    # 2. Find all rows belonging to duplicate customer-month groups.
    duplicate_mask = usage.duplicated(
        subset=["customer_id", "month"],
        keep=False,
    )

    duplicates = usage.loc[duplicate_mask].sort_values(
        ["customer_id", "month"]
    )

    print(f"Duplicate rows: {len(duplicates)}")

    print(
        "Duplicate customer-month groups:",
        duplicates.groupby(["customer_id", "month"]).ngroups,
    )

    # 3. Inspect the number of rows in each duplicate group.
    group_sizes = duplicates.groupby(
        ["customer_id", "month"]
    ).size()

    print("\nDuplicate group size distribution:")
    print(group_sizes.value_counts().sort_index())

    # 4. Compare the usage values within each group.
    columns = [
        "workouts_completed",
        "minutes_active",
        "classes_booked",
        "support_tickets",
    ]

    identical_groups = duplicates.groupby(
        ["customer_id", "month"],
        dropna=False,
    )[columns].nunique(dropna=False).eq(1).all(axis=1)

    print(
        "\nGroups with identical usage values:",
        int(identical_groups.sum()),
    )

    print(
        "Groups with conflicting usage values:",
        int((~identical_groups).sum()),
    )

    # 5. Display a small sample for manual inspection.
    print("\nFirst 20 duplicate rows:")
    print(duplicates.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
