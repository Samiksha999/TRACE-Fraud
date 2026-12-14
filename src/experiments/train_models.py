from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.load_data import load_dataset
from src.data.validate_data import validate_dataset
from src.data.preprocess import split_dataset

from src.models.baseline import build_baseline_model
from src.models.random_forest import build_random_forest
from src.models.xgboost_model import build_xgboost

from src.evaluation.metrics import evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def train_all_models():
    """Train and evaluate all TRACE-Fraud models."""

    config = load_config()

    print("\n===== STEP 1: LOADING DATASET =====")
    df = load_dataset()

    print("\n===== STEP 2: VALIDATING DATASET =====")
    validate_dataset(df)

    print("\n===== STEP 3: SPLITTING DATASET =====")

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        target_column=config["experiment"]["target_column"],
        test_size=config["experiment"]["test_size"],
        random_state=config["experiment"]["random_state"]
    )

    fraud_count = int(y_train.sum())
    legitimate_count = len(y_train) - fraud_count

    if fraud_count == 0:
        raise ValueError("Training data contains no fraud cases.")

    scale_pos_weight = legitimate_count / fraud_count

    models = {
        "Logistic Regression": build_baseline_model(),
        "Random Forest": build_random_forest(),
        "XGBoost": build_xgboost()
    }

    models["XGBoost"].set_params(
        scale_pos_weight=scale_pos_weight
    )

    results = []

    print("\n===== STEP 4: MODEL TRAINING AND EVALUATION =====")

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        print(f"{model_name} training completed.")

        metrics = evaluate_model(model, X_test, y_test)

        metrics["model"] = model_name
        results.append(metrics)

    print("\n===== STEP 5: SAVING RESULTS =====")

    results_df = pd.DataFrame(results)

    output_dir = PROJECT_ROOT / "results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "model_comparison.csv"

    results_df.to_csv(output_file, index=False)

    print(f"\nResults saved to: {output_file}")

    print("\n===== FINAL MODEL COMPARISON =====")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":
    train_all_models()
