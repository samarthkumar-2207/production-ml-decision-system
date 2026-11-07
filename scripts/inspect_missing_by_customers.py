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

    missing_per_customer = (
        missing.groupby("customer_id")
        .size()
    )

    print("Customers affected:", len(missing_per_customer))

    print("\nMissing records per customer:")
    print(
        missing_per_customer
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTop 15 customers with most missing records:")
    print(
        missing_per_customer
        .sort_values(ascending=False)
        .head(15)
        .to_string()
    )


if __name__ == "__main__":
    main()