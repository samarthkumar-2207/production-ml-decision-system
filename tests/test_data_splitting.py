
import pandas as pd
import pytest

from production_ml_decision_system.data_splitting import split_by_time


def make_dataset():
    months = pd.period_range(
        start="2024-07",
        end="2025-11",
        freq="M",
    )

    return pd.DataFrame({
        "snapshot_month": months,
        "has_current_usage": [True] * len(months),
        "churn_next_month": [0] * len(months),
    })


def test_split_by_time_uses_correct_months():
    featured = make_dataset()

    train, validation, test = split_by_time(featured)

    assert train["snapshot_month"].max() == pd.Period("2025-06", freq="M")
    assert validation["snapshot_month"].min() == pd.Period("2025-07", freq="M")
    assert validation["snapshot_month"].max() == pd.Period("2025-09", freq="M")
    assert test["snapshot_month"].min() == pd.Period("2025-10", freq="M")
    assert test["snapshot_month"].max() == pd.Period("2025-11", freq="M")


def test_split_by_time_excludes_ineligible_snapshots():
    featured = make_dataset()
    featured.loc[0, "has_current_usage"] = False

    train, validation, test = split_by_time(featured)

    assert len(train) == 11
    assert len(validation) == 3
    assert len(test) == 2


def test_split_by_time_rejects_missing_columns():
    featured = pd.DataFrame({
        "snapshot_month": pd.period_range(
            "2024-07", periods=3, freq="M"
        )
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        split_by_time(featured)


def test_split_by_time_rejects_unexpected_months():
    featured = make_dataset()
    featured.loc[0, "snapshot_month"] = pd.Period("2025-12", freq="M")

    with pytest.raises(ValueError, match="Unexpected snapshot months"):
        split_by_time(featured)


def test_split_by_time_rejects_missing_snapshot_month():
    featured = make_dataset()
    featured.loc[0, "snapshot_month"] = pd.NaT

    with pytest.raises(ValueError, match="snapshot_month contains missing values"):
        split_by_time(featured)


def test_split_by_time_rejects_empty_split():
    featured = make_dataset()

    validation_mask = featured["snapshot_month"].between(
        pd.Period("2025-07", freq="M"),
        pd.Period("2025-09", freq="M"),
    )

    featured.loc[validation_mask, "has_current_usage"] = False

    with pytest.raises(ValueError, match="One or more data splits are empty"):
        split_by_time(featured)

def test_split_by_time_does_not_modify_original_dataset():
    featured = make_dataset()
    original = featured.copy(deep=True)

    split_by_time(featured)

    pd.testing.assert_frame_equal(featured, original)

def test_split_by_time_rejects_invalid_snapshot_month_type():
    featured = make_dataset()
    featured["snapshot_month"] = featured["snapshot_month"].astype(str)

    with pytest.raises(ValueError, match="monthly Period"):
        split_by_time(featured)