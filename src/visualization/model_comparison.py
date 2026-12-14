import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/tables/model_comparison.csv")

metrics = ["Precision", "Recall", "F1 Score", "ROC AUC", "Average Precision"]

ax = df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

ax.set_title("TRACE-Fraud: Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.set_ylim(0, 1.05)
ax.legend(title="Metrics", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("results/figures/model_comparison.png", dpi=300)
plt.show()

print("Saved: results/figures/model_comparison.png")
