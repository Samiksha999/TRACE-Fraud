import matplotlib.pyplot as plt
from src.data.load_data import load_dataset

df = load_dataset()
counts = df["Class"].value_counts().sort_index()

labels = ["Legitimate", "Fraud"]
percentages = counts / counts.sum() * 100

plt.figure(figsize=(8, 6))
plt.pie(
    percentages,
    labels=labels,
    autopct="%1.4f%%",
    startangle=90
)
plt.title("TRACE-Fraud: Transaction Class Proportions")
plt.tight_layout()
plt.savefig(
    "results/figures/class_proportions.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("Class proportions visualization saved successfully!")
