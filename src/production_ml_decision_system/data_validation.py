
from pathlib import Path

import pandas as pd


# Expected columns in each source file.
SUBSCRIPTION_COLUMNS = {
    "customer_id",
    "signup_date",
    "plan_type",
    "plan_tier",
    "monthly_price",
    "acquisition_channel",
    "primary_device",
    "age_group",
    "churned",
    "churn_date",
    "cancel_reason",
}

USAGE_COLUMNS = {
    "customer_id",
    "month",
    "workouts_completed",
    "minutes_active",
    "classes_booked",
    "support_tickets",
}

USAGE_NUMERIC_COLUMNS = [
    "workouts_completed",
    "minutes_active",
    "classes_booked",
    "support_tickets",
]


def validate_columns(
    dataframe: pd.DataFrame,
    expected_columns: set[str],
    dataset_name: str,
) -> None:
    """Require the exact expected column names."""
    actual_columns = set(dataframe.columns)

    missing = expected_columns - actual_columns
    unexpected = actual_columns - expected_columns

    if missing or unexpected:
        raise ValueError(
            f"{dataset_name} schema mismatch. "
            f"Missing columns: {sorted(missing)}. "
            f"Unexpected columns: {sorted(unexpected)}."
        )

def validate_subscriptions(path: str | Path) -> pd.DataFrame:
    """Load and validate subscription records."""
    dataframe = pd.read_csv(path)

    validate_columns(
        dataframe,
        SUBSCRIPTION_COLUMNS,
        "subscriptions",
    )
    if dataframe["customer_id"].isna().any():
        raise ValueError("Missing customer_id in subscriptions.")

    if dataframe["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer_id in subscriptions.")

    if not pd.api.types.is_numeric_dtype(dataframe["customer_id"]):
        raise ValueError("Subscription customer_id must be numeric.")

    if not set(dataframe["churned"].dropna().unique()).issubset(
        {"yes", "no"}
    ):
        raise ValueError("Invalid values in subscriptions.churned.")

    if dataframe["churned"].isna().any():
        raise ValueError("Missing values in subscriptions.churned.")

    dataframe["signup_date"] = pd.to_datetime(
        dataframe["signup_date"],
        errors="raise",
    )
    dataframe["churn_date"] = pd.to_datetime(
        dataframe["churn_date"],
        errors="raise",
    )

    if dataframe["signup_date"].isna().any():
        raise ValueError("Missing signup_date.")

    if (
        dataframe["churn_date"].notna()
        & (dataframe["churn_date"] < dataframe["signup_date"])
    ).any():
        raise ValueError("A churn date occurs before signup.")

    churned = dataframe["churned"].eq("yes")
    not_churned = dataframe["churned"].eq("no")

    if dataframe.loc[churned, "churn_date"].isna().any():
        raise ValueError("A churned customer has no churn_date.")

    if dataframe.loc[not_churned, "churn_date"].notna().any():
        raise ValueError("A non-churned customer has a churn_date.")

    if dataframe["monthly_price"].isna().any():
        raise ValueError("Missing monthly_price.")

    dataframe["monthly_price"] = pd.to_numeric(
        dataframe["monthly_price"],
        errors="raise",
    )

    if (dataframe["monthly_price"] < 0).any():
        raise ValueError("Negative monthly_price.")

    return dataframe

def validate_usage(path: str | Path) -> pd.DataFrame:
    """Load and validate usage records without removing duplicates."""
    dataframe = pd.read_csv(path)

    validate_columns(
        dataframe,
        USAGE_COLUMNS,
        "usage",
    )

    if dataframe["customer_id"].isna().any():
        raise ValueError("Missing customer_id in usage.")

    if not pd.api.types.is_numeric_dtype(dataframe["customer_id"]):
        raise ValueError("Usage customer_id must be numeric.")

    if dataframe["month"].isna().any():
        raise ValueError("Missing month in usage.")

    dataframe["month"] = pd.PeriodIndex(
    dataframe["month"],
    freq="M",
   )
    for column in USAGE_NUMERIC_COLUMNS:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="raise",
        )

        # Missing values are allowed, but infinite values are not.
        if not dataframe[column].dropna().map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all():
            raise ValueError(
                f"Non-finite values found in usage.{column}."
            )

        if (dataframe[column].dropna() < 0).any():
            raise ValueError(
                f"Negative values found in usage.{column}."
            )

    duplicate_mask = dataframe.duplicated(
        subset=["customer_id", "month"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicate_rows = int(duplicate_mask.sum())
        duplicate_groups = int(
            dataframe.loc[
                duplicate_mask, ["customer_id", "month"]
            ].drop_duplicates().shape[0]
        )

        print(
    "WARNING: Found "
    f"{duplicate_groups} duplicate customer-month groups "
    f"covering {duplicate_rows} rows. "
    "Duplicate handling is deferred to clean_usage_data()."
)

    return dataframe


def audit_datasets(data_directory: str | Path) -> dict:
    """Validate both datasets and report a summary."""
    data_directory = Path(data_directory)

    subscriptions = validate_subscriptions(
        data_directory / "subscriptions.csv"
    )
    usage = validate_usage(
        data_directory / "usage.csv"
    )

    subscription_ids = set(subscriptions["customer_id"])
    usage_ids = set(usage["customer_id"])

    unknown_customers = usage_ids - subscription_ids

    if unknown_customers:
        raise ValueError(
            f"{len(unknown_customers)} usage customers "
            "do not exist in subscriptions."
        )

    # Check that usage never occurs before signup.
    signup_by_customer = subscriptions.set_index(
        "customer_id"
    )["signup_date"]

    signup_month = usage["customer_id"].map(
        signup_by_customer
    ).dt.to_period("M")

    if (usage["month"] < signup_month).any():
        raise ValueError("Usage exists before customer signup.")

    duplicate_mask = usage.duplicated(
        subset=["customer_id", "month"],
        keep=False,
    )

    duplicate_groups = int(
        usage.loc[
            duplicate_mask, ["customer_id", "month"]
        ].drop_duplicates().shape[0]
    )

    return {
        "subscription_rows": len(subscriptions),
        "unique_subscription_customers": (
            subscriptions["customer_id"].nunique()
        ),
        "usage_rows": len(usage),
        "unique_usage_customers": usage["customer_id"].nunique(),
        "duplicate_customer_month_groups": duplicate_groups,
        "missing_minutes_active": int(
            usage["minutes_active"].isna().sum()
        ),
        "unknown_usage_customers": len(unknown_customers),
        "usage_before_signup": 0,
    }