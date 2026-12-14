import matplotlib.pyplot as plt
from src.data.load_data import load_dataset

df = load_dataset()

counts = df["Class"].value_counts().sort_index()

plt.figure(figsize=(9, 6))
plt.bar(
    ["Legitimate", "Fraud"],
    counts.values
)

plt.title("TRACE-Fraud: Class Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.tight_layout()

plt.savefig(
    "results/figures/class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Class distribution visualization saved successfully!")
