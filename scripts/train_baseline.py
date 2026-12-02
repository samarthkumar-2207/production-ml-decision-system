
from pathlib import Path

from production_ml_decision_system.feature_engineering import (
    build_feature_dataset,
    load_source_data,
)

from production_ml_decision_system.data_splitting import split_by_time

from production_ml_decision_system.modeling import (
    build_logistic_regression_pipeline,
    separate_features_target,
    evaluate_classifier,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"


CLASS_WEIGHT_EXPERIMENTS = {
    "Original": None,
    "Moderate 2": {0: 1, 1: 2},
}


THRESHOLDS = [
    round(x * 0.01, 2)
    for x in range(5, 31)
]


def evaluate_model(model, model_name, X_val, y_val):

    print("\n" + "=" * 65)
    print(f"MODEL: {model_name}")
    print("=" * 65)

    # Evaluate ranking performance
    default_metrics = evaluate_classifier(
        model,
        X_val,
        y_val,
    )

    print("\nRanking metrics:")
    print(f"PR-AUC: {default_metrics['pr_auc']:.4f}")
    print(f"ROC-AUC: {default_metrics['roc_auc']:.4f}")

    # Evaluate different classification thresholds
    print("\nThreshold comparison:")

    for threshold in THRESHOLDS:

        metrics = evaluate_classifier(
            model,
            X_val,
            y_val,
            threshold=threshold,
        )

        predicted_churners = (
            metrics["true_positives"]
            + metrics["false_positives"]
        )

        print(
            f"\nThreshold: {threshold:.2f} | "
            f"Flagged: {predicted_churners:,}"
        )

        print(
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )

        print(
            f"TP: {metrics['true_positives']:,} | "
            f"FP: {metrics['false_positives']:,} | "
            f"FN: {metrics['false_negatives']:,}"
        )

    return {
        "model": model_name,
        "pr_auc": default_metrics["pr_auc"],
        "roc_auc": default_metrics["roc_auc"],
    }


def main():

    # 1. Load and validate raw data
    subscriptions, usage = load_source_data(DATA_DIRECTORY)

    # 2. Build feature dataset
    # Duplicate cleaning happens internally here.
    featured = build_feature_dataset(
        subscriptions,
        usage,
    )

    # 3. Create temporal splits
    train, validation, test = split_by_time(featured)

    # 4. Separate features and target
    X_train, y_train = separate_features_target(train)
    X_val, y_val = separate_features_target(validation)

    print("\n=== DATA INFORMATION ===")
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Training churners:", int(y_train.sum()))
    print("Training non-churners:", int((y_train == 0).sum()))

    experiment_results = []

    # 5. Train and evaluate each experiment
    for experiment_name, class_weight in CLASS_WEIGHT_EXPERIMENTS.items():

        print(f"\nTraining {experiment_name} Logistic Regression...")

        model = build_logistic_regression_pipeline(
            class_weight=class_weight
        )

        model.fit(X_train, y_train)

        print("Training completed.")

        results = evaluate_model(
            model,
            experiment_name,
            X_val,
            y_val,
        )

        experiment_results.append(results)

    # 6. Compare ranking performance
    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        f"{'Model':<20}"
        f"{'PR-AUC':>12}"
        f"{'ROC-AUC':>12}"
    )

    for result in experiment_results:

        print(
            f"{result['model']:<20}"
            f"{result['pr_auc']:>12.4f}"
            f"{result['roc_auc']:>12.4f}"
        )

    # Test data intentionally remains untouched.


if __name__ == "__main__":
    main()
