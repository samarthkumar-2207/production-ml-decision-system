from pathlib import Path
import pandas as pd


def main() -> None:
    usage_path = Path("data/raw/usage.csv")
    usage = pd.read_csv(usage_path)

    usage = usage.drop_duplicates(
        subset=["customer_id", "month"],
        keep="first",
    )

    missing = usage[usage["minutes_active"].isna()]

    repeated_customers = (
        missing.groupby("customer_id")
        .agg(
            missing_count=("month", "size"),
            missing_months=("month", list),
        )
    )

    repeated_customers = repeated_customers[
        repeated_customers["missing_count"] > 1
    ]

    print("Customers with repeated missing values:")
    print(repeated_customers.to_string())


if __name__ == "__main__":
    main()