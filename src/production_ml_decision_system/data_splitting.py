
import pandas as pd


def split_by_time(
    featured: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    required_columns = {
        "snapshot_month",
        "has_current_usage",
        "churn_next_month",
    }

    missing_columns = required_columns - set(featured.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    snapshot_dtype = featured["snapshot_month"].dtype

    if not isinstance(snapshot_dtype, pd.PeriodDtype):
        raise ValueError(
            "snapshot_month must use monthly Period values."
        )

    if not isinstance(snapshot_dtype.freq, pd.offsets.MonthEnd):
       raise ValueError(
        "snapshot_month must use monthly Period values."
    )

    eligible = featured.loc[
        featured["has_current_usage"]
    ].copy()

    if eligible["snapshot_month"].isna().any():
        raise ValueError("snapshot_month contains missing values.")

    expected_months = pd.period_range(
        start="2024-07",
        end="2025-11",
        freq="M",
    )

    unexpected_months = (
        set(eligible["snapshot_month"].unique())
        - set(expected_months)
    )

    if unexpected_months:
        raise ValueError(
            f"Unexpected snapshot months: {unexpected_months}"
        )

    train = eligible.loc[
        eligible["snapshot_month"] <= pd.Period("2025-06", freq="M")
    ].copy()

    validation = eligible.loc[
        eligible["snapshot_month"].between(
            pd.Period("2025-07", freq="M"),
            pd.Period("2025-09", freq="M"),
        )
    ].copy()

    test = eligible.loc[
        eligible["snapshot_month"].between(
            pd.Period("2025-10", freq="M"),
            pd.Period("2025-11", freq="M"),
        )
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("One or more data splits are empty.")

    return train, validation, test
