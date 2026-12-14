from pathlib import Path
import matplotlib.pyplot as plt
import shap

from src.data.load_data import load_dataset
from src.data.preprocess import split_dataset
from src.models.xgboost_model import build_xgboost

df = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(df)

model = build_xgboost()
model.fit(X_train, y_train)

fraud_indices = y_test[y_test == 1].index

if len(fraud_indices) == 0:
    raise ValueError("No fraud samples found.")

fraud_sample = X_test.loc[[fraud_indices[0]]]

explainer = shap.TreeExplainer(model)
shap_values = explainer(fraud_sample)

Path("results/figures").mkdir(parents=True, exist_ok=True)

shap.plots.waterfall(shap_values[0], max_display=15, show=False)
plt.tight_layout()
plt.savefig(
    "results/figures/shap_waterfall_fraud.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("SUCCESS: Individual fraud explanation generated!")
