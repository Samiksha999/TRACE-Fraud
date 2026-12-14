from pathlib import Path
import pandas as pd
import shap

from src.data.load_data import load_dataset
from src.data.preprocess import split_dataset
from src.models.xgboost_model import build_xgboost

print("Loading dataset...")
df = load_dataset()

X_train, X_test, y_train, y_test = split_dataset(df)

print("Training XGBoost...")
model = build_xgboost()
model.fit(X_train, y_train)

print("Calculating SHAP feature importance...")
sample = X_test.sample(n=min(2000, len(X_test)), random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer(sample)

importance = pd.DataFrame({
    "Feature": sample.columns,
    "Mean_Absolute_SHAP": abs(shap_values.values).mean(axis=0)
})

importance = importance.sort_values(
    "Mean_Absolute_SHAP", ascending=False
)

Path("results/tables").mkdir(parents=True, exist_ok=True)

importance.to_csv(
    "results/tables/shap_feature_importance.csv",
    index=False
)

print("\n===== TOP 15 FRAUD FEATURES =====")
print(importance.head(15).to_string(index=False))

print("\nSUCCESS: SHAP importance table saved!")
