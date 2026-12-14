from pathlib import Path
import matplotlib.pyplot as plt
import shap

from src.data.load_data import load_dataset
from src.data.preprocess import split_dataset
from src.models.xgboost_model import build_xgboost

# Load and split dataset
df = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(df)

# Train XGBoost
model = build_xgboost()
model.fit(X_train, y_train)

# Explain a sample
sample = X_test.sample(n=min(500, len(X_test)), random_state=42)

explainer = shap.TreeExplainer(model)
shap_values = explainer(sample)

# Save SHAP visualization
Path("results/figures").mkdir(parents=True, exist_ok=True)

shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.tight_layout()
plt.savefig(
    "results/figures/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("SUCCESS: SHAP explanation saved!")
print("Location: results/figures/shap_summary.png")
