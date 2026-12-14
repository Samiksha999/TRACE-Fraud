from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

from src.data.load_data import load_dataset
from src.data.preprocess import split_dataset
from src.models.xgboost_model import build_xgboost

print("Loading dataset...")
df = load_dataset()

X_train, X_test, y_train, y_test = split_dataset(df)

print("Training XGBoost...")
model = build_xgboost()
model.fit(X_train, y_train)

print("Analysing classification thresholds...")
probabilities = model.predict_proba(X_test)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_test, probabilities
)

results = []

for threshold in [0.10, 0.20, 0.30, 0.40, 0.50]:
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1_Score": f1_score(y_test, predictions, zero_division=0)
    })

threshold_df = pd.DataFrame(results)

Path("results/tables").mkdir(parents=True, exist_ok=True)
threshold_df.to_csv(
    "results/tables/threshold_analysis.csv",
    index=False
)

print("\n===== THRESHOLD ANALYSIS =====")
print(threshold_df.to_string(index=False))

print("\nSUCCESS: Threshold analysis saved!")
