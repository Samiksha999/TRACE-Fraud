from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"


def load_dataset(filename="creditcard.csv"):
    """Load the raw fraud detection dataset."""

    file_path = RAW_DATA_PATH / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "Class" not in df.columns:
        raise ValueError(
            "Target column 'Class' is missing."
        )

    print("Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")

    return df


if __name__ == "__main__":
    dataset = load_dataset()
    print(dataset.head())
