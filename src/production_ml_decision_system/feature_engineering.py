from pathlib import Path

import pandas as pd

from production_ml_decision_system.data_validation import (
   USAGE_NUMERIC_COLUMNS,
   validate_subscriptions,
   validate_usage,
)

def load_source_data(
    data_directory: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the raw subscription and usage datasets."""

    data_directory = Path(data_directory)

    subscriptions = validate_subscriptions(
        data_directory / "subscriptions.csv"
    )

    usage = validate_usage(
        data_directory / "usage.csv"
    )

    return subscriptions, usage

def clean_usage_data(usage: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate customer-month records."""

    duplicate_groups = usage.groupby(
        ["customer_id", "month"]
    )[USAGE_NUMERIC_COLUMNS].nunique(dropna=False)

    conflicting_groups = duplicate_groups.gt(1).any(axis=1)

    if conflicting_groups.any():
        examples = conflicting_groups[
            conflicting_groups
        ].index.tolist()[:5]

        raise ValueError(
            "Conflicting usage records found for the same "
            f"customer-month. Examples: {examples}"
        )

    cleaned_usage = usage.drop_duplicates(
        subset=["customer_id", "month"],
        keep="first",
    ).copy()

    return cleaned_usage

def generate_customer_snapshots(
    subscriptions: pd.DataFrame,
    start_month: str = "2024-07",
    end_month: str = "2025-11",
) -> pd.DataFrame:
    """Generate eligible customer-month snapshots."""

    months = pd.DataFrame({
        "snapshot_month": pd.period_range(
            start=start_month,
            end=end_month,
            freq="M",
        )
    })

    snapshots = subscriptions.merge(
        months,
        how="cross",
    )

    snapshots["snapshot_month_end"] = (
    snapshots["snapshot_month"]
    .dt.to_timestamp(how="end")
    )

    eligible = (
        (snapshots["signup_date"] <= snapshots["snapshot_month_end"])
        & (
            snapshots["churn_date"].isna()
            | (
                snapshots["churn_date"]
                > snapshots["snapshot_month_end"]
            )
        )
    )

    snapshots = snapshots.loc[eligible].copy()

    return snapshots.reset_index(drop=True)


def attach_current_month_usage(
    snapshots: pd.DataFrame,
    usage: pd.DataFrame,
) -> pd.DataFrame:
    """Attach usage records belonging to each snapshot month."""

    current_usage = usage.rename(
        columns={
            column: f"{column}_current"
            for column in USAGE_NUMERIC_COLUMNS
        }
    )

    merged = snapshots.merge(
        current_usage,
        left_on=["customer_id", "snapshot_month"],
        right_on=["customer_id", "month"],
        how="left",
        validate="one_to_one",
        indicator="_usage_merge",
    )

    merged["has_current_usage"] = (
        merged["_usage_merge"] == "both"
    )

    merged = merged.drop(
        columns=["month", "_usage_merge"]
    )

    return merged



def attach_historical_usage(
    snapshots: pd.DataFrame,
    usage: pd.DataFrame,
) -> pd.DataFrame:
    """Attach usage from the previous two months to each snapshot."""

    merged = snapshots.copy()

    for months_before in (1, 2):
        suffix = f"m{months_before}"

        merged["_usage_month"] = (
            merged["snapshot_month"] - months_before
        )

        historical_usage = usage.rename(
            columns={
                "month": "_usage_month",
                **{
                    column: f"{column}_{suffix}"
                    for column in USAGE_NUMERIC_COLUMNS
                },
            }
        )

        merged = merged.merge(
            historical_usage,
            on=["customer_id", "_usage_month"],
            how="left",
            validate="one_to_one",
            indicator="_usage_merge",
        )

        merged[f"has_usage_{suffix}"] = (
            merged["_usage_merge"] == "both"
        )

        merged = merged.drop(
            columns=["_usage_month", "_usage_merge"]
        )

    return merged



def calculate_usage_features(
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate three-month averages and month-over-month changes."""

    featured = snapshots.copy()

    for column in USAGE_NUMERIC_COLUMNS:
        current = featured[f"{column}_current"]
        previous = featured[f"{column}_m1"]
        two_months_ago = featured[f"{column}_m2"]

        featured[f"{column}_3m_avg"] = featured[
            [
                f"{column}_current",
                f"{column}_m1",
                f"{column}_m2",
            ]
        ].mean(axis=1, skipna=False)

        featured[f"{column}_mom_change"] = (
            current - previous
        )

    featured["minutes_active_current_missing"] = (
        featured["minutes_active_current"].isna().astype(int)
    )

    return featured


def calculate_tenure(
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate customer tenure in completed calendar months."""

    featured = snapshots.copy()

    featured["tenure_months"] = (
        featured["snapshot_month"]
        - featured["signup_date"].dt.to_period("M")
    ).apply(lambda difference: difference.n)

    return featured


def add_churn_target(
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """Label whether a customer churns during the next calendar month."""

    featured = snapshots.copy()

    snapshot_month_end = (
        featured["snapshot_month"]
        .dt.to_timestamp(how="end")
    )

    next_month_end = (
        (featured["snapshot_month"] + 1)
        .dt.to_timestamp(how="end")
    )

    churned_next_month = (
        (featured["churn_date"] > snapshot_month_end)
        & (featured["churn_date"] <= next_month_end)
    )

    featured["churn_next_month"] = (
        churned_next_month.astype(int)
    )

    return featured



def normalize_plan_tier(
    subscriptions: pd.DataFrame,
) -> pd.DataFrame:

    subscriptions = subscriptions.copy()

    if "plan_tier" not in subscriptions.columns:
        return subscriptions

    subscriptions["plan_tier"] = (
        subscriptions["plan_tier"]
        .str.strip()
        .str.lower()
    )

    return subscriptions



def build_feature_dataset(
    subscriptions: pd.DataFrame,
    usage: pd.DataFrame,
    start_month: str = "2024-07",
    end_month: str = "2025-11",
) -> pd.DataFrame:
    """Build the complete customer-month feature dataset."""

    subscriptions = normalize_plan_tier(subscriptions)

    cleaned_usage = clean_usage_data(usage)

    snapshots = generate_customer_snapshots(
        subscriptions,
        start_month=start_month,
        end_month=end_month,
    )

    snapshots = calculate_tenure(snapshots)

    snapshots = attach_current_month_usage(
        snapshots,
        cleaned_usage,
    )

    snapshots = attach_historical_usage(
        snapshots,
        cleaned_usage,
    )

    featured = calculate_usage_features(snapshots)

    featured = add_churn_target(featured)

    return featured



