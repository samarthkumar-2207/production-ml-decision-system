from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

# Numerical features: 14
NUMERICAL_FEATURES = [
    "tenure_months",
    "monthly_price",
    "workouts_completed_current",
    "minutes_active_current",
    "classes_booked_current",
    "support_tickets_current",
    "workouts_completed_3m_avg",
    "minutes_active_3m_avg",
    "classes_booked_3m_avg",
    "support_tickets_3m_avg",
    "workouts_completed_mom_change",
    "minutes_active_mom_change",
    "classes_booked_mom_change",
    "support_tickets_mom_change",
]

# Categorical features: 5
CATEGORICAL_FEATURES = [
    "plan_type",
    "plan_tier",
    "acquisition_channel",
    "primary_device",
    "age_group",
]

# Binary feature: 1
BINARY_FEATURES = [
    "minutes_active_current_missing",
]


def build_preprocessor() -> ColumnTransformer:
  """Build the preprocessing pipeline for churn prediction."""

  numerical_pipeline = Pipeline(
    steps=[
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler()),
    ]
  )

  categorical_pipeline = Pipeline(
     steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
  )

  preprocessor = ColumnTransformer(
    transformers=[
      ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
      ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
      ("binary", "passthrough", BINARY_FEATURES),
    ],
    remainder="drop",
  )

  return preprocessor