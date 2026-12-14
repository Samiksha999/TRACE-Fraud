import pandas as pd
from src.data.load_data import load_dataset


def analyze_imbalance(df):
    counts = df["Class"].value_counts().sort_index()

    legitimate = int(counts.get(0, 0))
    fraud = int(counts.get(1, 0))
    total = legitimate + fraud

    fraud_percentage = fraud / total * 100
    legitimate_percentage = legitimate / total * 100
    imbalance_ratio = legitimate / fraud if fraud else float("inf")

    report = {
        "total_transactions": total,
        "legitimate_transactions": legitimate,
        "fraud_transactions": fraud,
        "legitimate_percentage": legitimate_percentage,
        "fraud_percentage": fraud_percentage,
        "imbalance_ratio": imbalance_ratio
    }

    print("\n===== TRACE-Fraud Imbalance Analysis =====")

    for key, value in report.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float)
              else f"{key}: {value}")

    return report


if __name__ == "__main__":
    df = load_dataset()
    analyze_imbalance(df)
