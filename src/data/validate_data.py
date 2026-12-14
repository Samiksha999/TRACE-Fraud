import pandas as pd


def validate_dataset(df, target_column="Class"):
    """Validate the structure and contents of a fraud detection dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing."
        )

    if df.isnull().values.any():
        raise ValueError(
            f"Dataset contains {df.isnull().sum().sum()} missing values."
        )

    labels = set(df[target_column].unique())

    if not labels.issubset({0, 1}):
        raise ValueError(
            "Target column must contain only 0 (legitimate) and 1 (fraud)."
        )

    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "fraud_transactions": int((df[target_column] == 1).sum()),
        "legitimate_transactions": int((df[target_column] == 0).sum()),
        "fraud_percentage": round(
            (df[target_column].mean() * 100), 4
        ),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    print("Dataset validation successful!")
    for key, value in report.items():
        print(f"{key}: {value}")

    return report


if __name__ == "__main__":
    sample = pd.DataFrame({
        "Amount": [100, 250, 50, 900],
        "Class": [0, 0, 1, 0]
    })

    validate_dataset(sample)
