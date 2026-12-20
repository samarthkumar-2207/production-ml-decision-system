
import pandas as pd
import pytest

from production_ml_decision_system.data_validation import (
    validate_columns,
    validate_usage,
    validate_subscriptions,
    audit_datasets,
)


def test_validate_columns_accepts_correct_schema():
    dataframe = pd.DataFrame(
        {
            "customer_id": [1],
            "month": ["2025-01"],
        }
    )

    validate_columns(
        dataframe,
        {"customer_id", "month"},
        "test",
    )


def test_validate_columns_rejects_missing_column():
    dataframe = pd.DataFrame(
        {"customer_id": [1]}
    )

    with pytest.raises(ValueError, match="schema mismatch"):
        validate_columns(
            dataframe,
            {"customer_id", "month"},
            "test",
        )


def test_validate_usage_rejects_negative_workouts(tmp_path):
    path = tmp_path / "usage.csv"

    dataframe = pd.DataFrame(
        {
            "customer_id": [1],
            "month": ["2025-01"],
            "workouts_completed": [-1],
            "minutes_active": [20],
            "classes_booked": [2],
            "support_tickets": [0],
        }
    )

    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Negative values"):
        validate_usage(path)


def test_validate_usage_allows_missing_minutes(tmp_path):
    path = tmp_path / "usage.csv"

    dataframe = pd.DataFrame(
        {
            "customer_id": [1],
            "month": ["2025-01"],
            "workouts_completed": [3],
            "minutes_active": [None],
            "classes_booked": [2],
            "support_tickets": [0],
        }
    )

    dataframe.to_csv(path, index=False)

    result = validate_usage(path)

    assert len(result) == 1
    assert pd.isna(result.loc[0, "minutes_active"])


def test_validate_usage_reports_but_preserves_duplicates(
    tmp_path,
    capsys,
):
    path = tmp_path / "usage.csv"

    dataframe = pd.DataFrame(
        {
            "customer_id": [1, 1],
            "month": ["2025-01", "2025-01"],
            "workouts_completed": [3, 3],
            "minutes_active": [20, 20],
            "classes_booked": [2, 2],
            "support_tickets": [0, 0],
        }
    )

    dataframe.to_csv(path, index=False)

    result = validate_usage(path)

    assert len(result) == 2
    assert "WARNING" in capsys.readouterr().out


def test_validate_usage_rejects_missing_month(tmp_path):
    path = tmp_path / "usage.csv"

    dataframe = pd.DataFrame(
        {
            "customer_id": [1],
            "month": [None],
            "workouts_completed": [3],
            "minutes_active": [20],
            "classes_booked": [2],
            "support_tickets": [0],
        }
    )

    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing month"):
        validate_usage(path)


def test_validate_usage_rejects_infinite_values(tmp_path):
    path = tmp_path / "usage.csv"

    dataframe = pd.DataFrame(
        {
            "customer_id": [1],
            "month": ["2025-01"],
            "workouts_completed": [3],
            "minutes_active": [float("inf")],
            "classes_booked": [2],
            "support_tickets": [0],
        }
    )

    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Non-finite values"):
        validate_usage(path)

def make_subscriptions():
    return pd.DataFrame(
        {
            "customer_id": [1, 2],
            "signup_date": ["2025-01-01", "2025-02-01"],
            "plan_type": ["monthly", "annual"],
            "plan_tier": ["basic", "premium"],
            "monthly_price": [499, 999],
            "acquisition_channel": ["organic", "paid"],
            "primary_device": ["mobile", "desktop"],
            "age_group": ["18-25", "26-35"],
            "churned": ["yes", "no"],
            "churn_date": ["2025-03-01", None],
            "cancel_reason": ["price", None],
        }
    )


def test_validate_subscriptions_accepts_valid_data(tmp_path):
    path = tmp_path / "subscriptions.csv"
    make_subscriptions().to_csv(path, index=False)

    result = validate_subscriptions(path)

    assert len(result) == 2
    assert pd.api.types.is_numeric_dtype(result["monthly_price"])
    assert pd.api.types.is_datetime64_any_dtype(result["signup_date"])


def test_validate_subscriptions_rejects_duplicate_customers(tmp_path):
    path = tmp_path / "subscriptions.csv"
    dataframe = make_subscriptions()
    dataframe.loc[1, "customer_id"] = 1
    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate customer_id"):
        validate_subscriptions(path)


def test_validate_subscriptions_rejects_churned_customer_without_date(
    tmp_path,
):
    path = tmp_path / "subscriptions.csv"
    dataframe = make_subscriptions()
    dataframe.loc[0, "churn_date"] = None
    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="no churn_date"):
        validate_subscriptions(path)


def test_validate_subscriptions_rejects_churn_before_signup(tmp_path):
    path = tmp_path / "subscriptions.csv"
    dataframe = make_subscriptions()
    dataframe.loc[0, "churn_date"] = "2024-12-01"
    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="before signup"):
        validate_subscriptions(path)



def test_validate_subscriptions_rejects_missing_monthly_price(tmp_path):
    path = tmp_path / "subscriptions.csv"
    dataframe = make_subscriptions()
    dataframe.loc[0, "monthly_price"] = None
    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing monthly_price"):
        validate_subscriptions(path)


def test_validate_subscriptions_rejects_negative_monthly_price(tmp_path):
    path = tmp_path / "subscriptions.csv"
    dataframe = make_subscriptions()
    dataframe.loc[0, "monthly_price"] = -100
    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Negative monthly_price"):
        validate_subscriptions(path)


def test_validate_subscriptions_rejects_invalid_churned_values(tmp_path):
    path = tmp_path / "subscriptions.csv"
    dataframe = make_subscriptions()
    dataframe.loc[0, "churned"] = "maybe"
    dataframe.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Invalid values"):
        validate_subscriptions(path)



def test_audit_datasets_rejects_unknown_usage_customers(tmp_path):
    subscriptions = make_subscriptions()

    usage = pd.DataFrame(
        {
            "customer_id": [999],
            "month": ["2025-04"],
            "workouts_completed": [3],
            "minutes_active": [20],
            "classes_booked": [2],
            "support_tickets": [0],
        }
    )

    subscriptions.to_csv(
        tmp_path / "subscriptions.csv",
        index=False,
    )
    usage.to_csv(
        tmp_path / "usage.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="do not exist in subscriptions"):
        audit_datasets(tmp_path)


def test_audit_datasets_rejects_usage_before_signup(tmp_path):
    subscriptions = make_subscriptions()

    usage = pd.DataFrame(
        {
            "customer_id": [1],
            "month": ["2024-12"],
            "workouts_completed": [3],
            "minutes_active": [20],
            "classes_booked": [2],
            "support_tickets": [0],
        }
    )

    subscriptions.to_csv(
        tmp_path / "subscriptions.csv",
        index=False,
    )
    usage.to_csv(
        tmp_path / "usage.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="Usage exists before customer signup"):
        audit_datasets(tmp_path)



def test_audit_datasets_returns_correct_summary(tmp_path):
    subscriptions = make_subscriptions()

    usage = pd.DataFrame(
        {
            "customer_id": [1, 2],
            "month": ["2025-02", "2025-02"],
            "workouts_completed": [3, 5],
            "minutes_active": [20, None],
            "classes_booked": [2, 1],
            "support_tickets": [0, 1],
        }
    )

    subscriptions.to_csv(
        tmp_path / "subscriptions.csv",
        index=False,
    )
    usage.to_csv(
        tmp_path / "usage.csv",
        index=False,
    )

    result = audit_datasets(tmp_path)

    assert result == {
        "subscription_rows": 2,
        "unique_subscription_customers": 2,
        "usage_rows": 2,
        "unique_usage_customers": 2,
        "duplicate_customer_month_groups": 0,
        "missing_minutes_active": 1,
        "unknown_usage_customers": 0,
        "usage_before_signup": 0,
    }
