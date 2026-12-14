from src.data.load_data import load_dataset
from src.data.validate_data import validate_dataset
from src.data.preprocess import split_dataset

from src.models.baseline import build_baseline_model
from src.models.random_forest import build_random_forest
from src.models.xgboost_model import build_xgboost

from src.evaluation.metrics import evaluate_model


def run_experiments():
    """Run baseline fraud detection experiments."""

    print("\n===== TRACE-Fraud Experiment Pipeline =====")

    # Load dataset
    df = load_dataset()

    # Validate dataset
    validate_dataset(df)

    # Split dataset
    X_train, X_test, y_train, y_test = split_dataset(df)

    print("\nTraining set:", X_train.shape)
    print("Testing set:", X_test.shape)

    # Initialize models
    models = {
        "Logistic Regression": build_baseline_model(),
        "Random Forest": build_random_forest(),
        "XGBoost": build_xgboost()
    }

    # Train and evaluate
    for name, model in models.items():
        print(f"\n===== Training {name} =====")

        model.fit(X_train, y_train)

        print(f"\n===== Evaluating {name} =====")
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    run_experiments()

