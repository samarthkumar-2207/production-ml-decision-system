from pathlib import Path
import pandas as pd


def main() -> None:
    usage_path = Path("data/raw/usage.csv")
    usage = pd.read_csv(usage_path)

    usage = usage.drop_duplicates(
        subset=["customer_id", "month"],
        keep="first",
    )

    usage["minutes_status"] = (
        usage["minutes_active"]
        .isna()
        .map({
            True: "Missing",
            False: "Available",
        })
    )

    columns = [
        "workouts_completed",
        "classes_booked",
        "support_tickets",
    ]

    comparison = (
        usage.groupby("minutes_status")[columns]
        .agg(["mean", "median"])
        .round(2)
    )

    print("Usage patterns by active-minutes availability:")
    print(comparison.to_string())


if __name__ == "__main__":
    main()