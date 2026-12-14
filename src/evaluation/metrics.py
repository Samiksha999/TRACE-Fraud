import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained fraud detection model."""

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "average_precision": average_precision_score(
            y_test, probabilities
        )
    }

    print("\n===== TRACE-Fraud Evaluation =====")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\n===== Confusion Matrix =====")
    print(confusion_matrix(y_test, predictions))

    print("\n===== Classification Report =====")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return metrics


if __name__ == "__main__":
    print("TRACE-Fraud evaluation module created successfully.")

