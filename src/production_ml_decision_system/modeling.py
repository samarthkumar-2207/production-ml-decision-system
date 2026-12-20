
import pandas as pd


from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


from production_ml_decision_system.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    build_preprocessor,
)


FEATURE_COLUMNS = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
    + BINARY_FEATURES
)

TARGET_COLUMN = "churn_next_month"


def separate_features_target(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = set(required_columns) - set(dataset.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    X = dataset[FEATURE_COLUMNS].copy()
    y = dataset[TARGET_COLUMN].copy()

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if not y.isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    return X, y.astype(int)


def prepare_model_data(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:

    X_train, y_train = separate_features_target(train)
    X_val, y_val = separate_features_target(validation)
    X_test, y_test = separate_features_target(test)

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)

    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    return {
        "X_train": X_train_processed,
        "X_val": X_val_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
    }


def build_logistic_regression_pipeline(
    class_weight=None,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def evaluate_classifier(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.5,
) -> dict:

    if (
    not isinstance(threshold, (int, float))
    or isinstance(threshold, bool)
    or not pd.notna(threshold)
    or not 0 <= threshold <= 1
):
        raise ValueError(
        "Threshold must be a finite number between 0 and 1 (inclusive)."
    )

    if len(X) == 0 or len(y) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if len(X) != len(y):
        raise ValueError(
            "X and y must contain the same number of rows."
        )

    if y.isna().any():
       raise ValueError("Evaluation target contains missing values.")

    if not y.isin([0, 1]).all():
       raise ValueError("Evaluation target must contain only 0 and 1.")

    if y.nunique() != 2:
       raise ValueError(
        "Evaluation data must contain both classes (0 and 1)."
    )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model must support positive class 1."
        )

    positive_class_index = classes.index(1)

    probabilities = model.predict_proba(X)[:, positive_class_index]

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "pr_auc": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }
