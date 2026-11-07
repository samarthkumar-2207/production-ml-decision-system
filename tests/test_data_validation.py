
import pandas as pd
import pytest

from production_ml_decision_system.data_validation import (
    validate_columns,
    validate_usage,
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
