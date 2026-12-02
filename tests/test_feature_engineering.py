
import pandas as pd
import pytest

from production_ml_decision_system.feature_engineering import (
    clean_usage_data,
    generate_customer_snapshots,
    attach_current_month_usage,
    attach_historical_usage,
    calculate_usage_features,
    build_feature_dataset,
    calculate_tenure,
    add_churn_target,
    normalize_plan_tier,
)


def test_clean_usage_removes_exact_duplicates():
    usage = pd.DataFrame({
        "customer_id": [101, 101, 102],
        "month": pd.PeriodIndex(
            ["2024-07", "2024-07", "2024-07"],
            freq="M",
        ),
        "workouts_completed": [5, 5, 3],
        "minutes_active": [120, 120, 90],
        "classes_booked": [2, 2, 1],
        "support_tickets": [0, 0, 1],
    })

    cleaned = clean_usage_data(usage)

    assert len(cleaned) == 2
    assert not cleaned.duplicated(
        subset=["customer_id", "month"]
    ).any()


def test_clean_usage_preserves_original_dataframe():
    usage = pd.DataFrame({
        "customer_id": [101, 101],
        "month": pd.PeriodIndex(
            ["2024-07", "2024-07"],
            freq="M",
        ),
        "workouts_completed": [5, 5],
        "minutes_active": [120, 120],
        "classes_booked": [2, 2],
        "support_tickets": [0, 0],
    })

    cleaned = clean_usage_data(usage)

    assert len(usage) == 2
    assert len(cleaned) == 1


def test_clean_usage_rejects_conflicting_duplicates():
    usage = pd.DataFrame({
        "customer_id": [101, 101],
        "month": pd.PeriodIndex(
            ["2024-07", "2024-07"],
            freq="M",
        ),
        "workouts_completed": [5, 5],
        "minutes_active": [120, 150],
        "classes_booked": [2, 2],
        "support_tickets": [0, 0],
    })

    with pytest.raises(ValueError, match="Conflicting usage"):
        clean_usage_data(usage)
def create_subscription_data():
    return pd.DataFrame({
        "customer_id": [101, 102, 103],
        "signup_date": pd.to_datetime([
            "2024-06-15",
            "2024-07-15",
            "2024-06-10",
        ]),
        "churn_date": pd.to_datetime([
            "2024-09-15",
            None,
            "2024-07-31",
        ]),
    })


def test_generates_only_eligible_snapshots():
    subscriptions = create_subscription_data()

    snapshots = generate_customer_snapshots(
        subscriptions,
        start_month="2024-07",
        end_month="2024-09",
    )

    customer_101 = snapshots[
        snapshots["customer_id"] == 101
    ]

    assert customer_101["snapshot_month"].tolist() == [
        pd.Period("2024-07", freq="M"),
        pd.Period("2024-08", freq="M"),
    ]


def test_customer_who_churns_on_month_end_is_not_eligible():
    subscriptions = create_subscription_data()

    snapshots = generate_customer_snapshots(
        subscriptions,
        start_month="2024-07",
        end_month="2024-07",
    )

    assert 103 not in snapshots["customer_id"].values


def test_customer_can_have_snapshot_in_signup_month():
    subscriptions = create_subscription_data()

    snapshots = generate_customer_snapshots(
        subscriptions,
        start_month="2024-07",
        end_month="2024-07",
    )

    assert 102 in snapshots["customer_id"].values


def test_snapshot_month_range_is_respected():
    subscriptions = create_subscription_data()

    snapshots = generate_customer_snapshots(
        subscriptions,
        start_month="2024-08",
        end_month="2024-09",
    )

    assert snapshots["snapshot_month"].min() == pd.Period(
        "2024-08", freq="M"
    )

    assert snapshots["snapshot_month"].max() == pd.Period(
        "2024-09", freq="M"
    )


def test_attaches_current_month_usage():
    snapshots = pd.DataFrame({
        "customer_id": [101, 102],
        "snapshot_month": pd.PeriodIndex(
            ["2024-07", "2024-07"],
            freq="M",
        ),
    })

    usage = pd.DataFrame({
        "customer_id": [101],
        "month": pd.PeriodIndex(
            ["2024-07"],
            freq="M",
        ),
        "workouts_completed": [8],
        "minutes_active": [240],
        "classes_booked": [2],
        "support_tickets": [0],
    })

    merged = attach_current_month_usage(
        snapshots,
        usage,
    )

    assert merged.loc[0, "workouts_completed_current"] == 8
    assert merged.loc[0, "has_current_usage"]
    assert not merged.loc[1, "has_current_usage"]
    assert pd.isna(
        merged.loc[1, "workouts_completed_current"]
    )


def test_missing_minutes_is_not_missing_usage_record():
    snapshots = pd.DataFrame({
        "customer_id": [101],
        "snapshot_month": pd.PeriodIndex(
            ["2024-07"],
            freq="M",
        ),
    })

    usage = pd.DataFrame({
        "customer_id": [101],
        "month": pd.PeriodIndex(
            ["2024-07"],
            freq="M",
        ),
        "workouts_completed": [8],
        "minutes_active": [float("nan")],
        "classes_booked": [2],
        "support_tickets": [0],
    })

    merged = attach_current_month_usage(
        snapshots,
        usage,
    )

    assert merged.loc[0, "has_current_usage"]
    assert pd.isna(merged.loc[0, "minutes_active_current"])


def test_attaches_previous_two_months_of_usage():
    snapshots = pd.DataFrame({
        "customer_id": [101],
        "snapshot_month": pd.PeriodIndex(
            ["2024-09"],
            freq="M",
        ),
    })

    usage = pd.DataFrame({
        "customer_id": [101, 101],
        "month": pd.PeriodIndex(
            ["2024-08", "2024-07"],
            freq="M",
        ),
        "workouts_completed": [6, 4],
        "minutes_active": [180, 120],
        "classes_booked": [2, 1],
        "support_tickets": [0, 1],
    })

    merged = attach_historical_usage(
        snapshots,
        usage,
    )

    assert merged.loc[0, "workouts_completed_m1"] == 6
    assert merged.loc[0, "workouts_completed_m2"] == 4

    assert merged.loc[0, "has_usage_m1"]
    assert merged.loc[0, "has_usage_m2"]

    assert len(merged) == len(snapshots)


def test_missing_historical_record_is_distinguished_from_missing_value():
    snapshots = pd.DataFrame({
        "customer_id": [101, 102],
        "snapshot_month": pd.PeriodIndex(
            ["2024-09", "2024-09"],
            freq="M",
        ),
    })

    usage = pd.DataFrame({
        "customer_id": [101],
        "month": pd.PeriodIndex(
            ["2024-08"],
            freq="M",
        ),
        "workouts_completed": [6],
        "minutes_active": [float("nan")],
        "classes_booked": [2],
        "support_tickets": [0],
    })

    merged = attach_historical_usage(
        snapshots,
        usage,
    )

    # Customer 101 has a record, but minutes_active is missing.
    assert merged.loc[0, "has_usage_m1"]
    assert pd.isna(merged.loc[0, "minutes_active_m1"])

    # Customer 102 has no August usage record.
    assert not merged.loc[1, "has_usage_m1"]
    assert pd.isna(merged.loc[1, "minutes_active_m1"])


def test_historical_usage_handles_year_boundary():
    snapshots = pd.DataFrame({
        "customer_id": [101],
        "snapshot_month": pd.PeriodIndex(
            ["2025-01"],
            freq="M",
        ),
    })

    usage = pd.DataFrame({
        "customer_id": [101, 101],
        "month": pd.PeriodIndex(
            ["2024-12", "2024-11"],
            freq="M",
        ),
        "workouts_completed": [8, 5],
        "minutes_active": [200, 150],
        "classes_booked": [3, 2],
        "support_tickets": [0, 1],
    })

    merged = attach_historical_usage(
        snapshots,
        usage,
    )

    assert merged.loc[0, "workouts_completed_m1"] == 8
    assert merged.loc[0, "workouts_completed_m2"] == 5


def test_calculates_three_month_averages_and_mom_changes():
    snapshots = pd.DataFrame({
        "workouts_completed_current": [8],
        "workouts_completed_m1": [6],
        "workouts_completed_m2": [4],

        "minutes_active_current": [240],
        "minutes_active_m1": [180],
        "minutes_active_m2": [120],

        "classes_booked_current": [3],
        "classes_booked_m1": [2],
        "classes_booked_m2": [1],

        "support_tickets_current": [2],
        "support_tickets_m1": [1],
        "support_tickets_m2": [0],
    })

    featured = calculate_usage_features(snapshots)

    assert featured.loc[0, "workouts_completed_3m_avg"] == 6
    assert featured.loc[0, "workouts_completed_mom_change"] == 2

    assert featured.loc[0, "minutes_active_3m_avg"] == 180
    assert featured.loc[0, "minutes_active_mom_change"] == 60

    assert featured.loc[0, "classes_booked_3m_avg"] == 2
    assert featured.loc[0, "classes_booked_mom_change"] == 1

    assert featured.loc[0, "support_tickets_3m_avg"] == 1
    assert featured.loc[0, "support_tickets_mom_change"] == 1


def test_missing_historical_value_produces_missing_average():
    snapshots = pd.DataFrame({
        "workouts_completed_current": [8],
        "workouts_completed_m1": [6],
        "workouts_completed_m2": [float("nan")],

        "minutes_active_current": [240],
        "minutes_active_m1": [180],
        "minutes_active_m2": [120],

        "classes_booked_current": [3],
        "classes_booked_m1": [2],
        "classes_booked_m2": [1],

        "support_tickets_current": [2],
        "support_tickets_m1": [1],
        "support_tickets_m2": [0],
    })

    featured = calculate_usage_features(snapshots)

    assert pd.isna(featured.loc[0, "workouts_completed_3m_avg"])
    assert featured.loc[0, "workouts_completed_mom_change"] == 2


def test_current_minutes_missing_indicator():
    snapshots = pd.DataFrame({
        "workouts_completed_current": [8, 8],
        "workouts_completed_m1": [6, 6],
        "workouts_completed_m2": [4, 4],

        "minutes_active_current": [float("nan"), 240],
        "minutes_active_m1": [180, 180],
        "minutes_active_m2": [120, 120],

        "classes_booked_current": [3, 3],
        "classes_booked_m1": [2, 2],
        "classes_booked_m2": [1, 1],

        "support_tickets_current": [2, 2],
        "support_tickets_m1": [1, 1],
        "support_tickets_m2": [0, 0],
    })

    featured = calculate_usage_features(snapshots)

    assert featured.loc[0, "minutes_active_current_missing"] == 1
    assert featured.loc[1, "minutes_active_current_missing"] == 0


def test_calculates_tenure_in_calendar_months():
    snapshots = pd.DataFrame({
        "signup_date": pd.to_datetime([
            "2024-07-15",
            "2024-07-31",
            "2024-12-20",
        ]),
        "snapshot_month": pd.PeriodIndex(
            ["2024-09", "2024-09", "2025-01"],
            freq="M",
        ),
    })

    featured = calculate_tenure(snapshots)

    assert featured["tenure_months"].tolist() == [2, 2, 1]



def test_labels_churn_during_following_calendar_month():
    snapshots = pd.DataFrame({
        "snapshot_month": pd.PeriodIndex(
            ["2024-09"] * 5,
            freq="M",
        ),
        "churn_date": pd.to_datetime([
            "2024-10-01",
            "2024-10-15",
            "2024-10-31",
            "2024-11-01",
            None,
        ]),
    })

    featured = add_churn_target(snapshots)

    assert featured["churn_next_month"].tolist() == [
        1, 1, 1, 0, 0
    ]


def test_churn_on_snapshot_month_end_is_not_next_month_churn():
    snapshots = pd.DataFrame({
        "snapshot_month": pd.PeriodIndex(
            ["2024-09"],
            freq="M",
        ),
        "churn_date": pd.to_datetime([
            "2024-09-30",
        ]),
    })

    featured = add_churn_target(snapshots)

    assert featured.loc[0, "churn_next_month"] == 0


def test_target_handles_year_boundary():
    snapshots = pd.DataFrame({
        "snapshot_month": pd.PeriodIndex(
            ["2024-12", "2024-12"],
            freq="M",
        ),
        "churn_date": pd.to_datetime([
            "2025-01-01",
            "2025-02-01",
        ]),
    })

    featured = add_churn_target(snapshots)

    assert featured["churn_next_month"].tolist() == [1, 0]


def test_builds_complete_feature_dataset():
    subscriptions = pd.DataFrame({
        "customer_id": [101],
        "signup_date": pd.to_datetime(["2024-07-01"]),
        "churn_date": pd.to_datetime([None]),
    })

    usage = pd.DataFrame({
        "customer_id": [101, 101],
        "month": pd.PeriodIndex(
            ["2024-07", "2024-08"],
            freq="M",
        ),
        "workouts_completed": [4, 8],
        "minutes_active": [120, 240],
        "classes_booked": [1, 3],
        "support_tickets": [0, 2],
    })

    featured = build_feature_dataset(
        subscriptions,
        usage,
        start_month="2024-07",
        end_month="2024-08",
    )

    # One customer, two eligible monthly snapshots.
    assert len(featured) == 2

    # Both snapshots have current-month usage.
    assert featured["has_current_usage"].all()

    # August's previous-month workouts come from July.
    august = featured.loc[
        featured["snapshot_month"] == pd.Period("2024-08", freq="M")
    ].iloc[0]

    assert august["workouts_completed_current"] == 8
    assert august["workouts_completed_m1"] == 4
    assert august["workouts_completed_mom_change"] == 4
    assert august["workouts_completed_3m_avg"] != august["workouts_completed_3m_avg"]

    # The first snapshot has no previous-month usage.
    july = featured.loc[
        featured["snapshot_month"] == pd.Period("2024-07", freq="M")
    ].iloc[0]

    assert not july["has_usage_m1"]


def test_normalize_plan_tier():
    subscriptions = pd.DataFrame({
        "plan_tier": ["Basic", "PLUS", "Premium", "basic"]
    })

    normalized = normalize_plan_tier(subscriptions)

    assert normalized["plan_tier"].tolist() == [
        "basic", "plus", "premium", "basic"
    ]

    # Original data must remain unchanged.
    assert subscriptions["plan_tier"].tolist() == [
        "Basic", "PLUS", "Premium", "basic"
    ]
