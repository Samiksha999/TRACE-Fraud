import matplotlib.pyplot as plt
import pandas as pd
from src.data.load_data import load_dataset

def plot_correlation_heatmap(df):
    correlation = df.corr(numeric_only=True)
    fraud_corr = correlation["Class"].drop("Class")
    top_features = fraud_corr.abs().nlargest(15).index.tolist()
    selected = top_features + ["Class"]
    matrix = correlation.loc[selected, selected]

    plt.figure(figsize=(12, 9))
    plt.imshow(matrix, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(selected)), selected, rotation=90)
    plt.yticks(range(len(selected)), selected)
    plt.title("Top Feature Correlations with Fraud")
    plt.tight_layout()
    plt.savefig("results/figures/feature_correlation.png", dpi=300)
    plt.show()
    print("Saved: results/figures/feature_correlation.png")
    print("\nFeatures most correlated with fraud:")
    print(fraud_corr.loc[top_features].sort_values(key=abs, ascending=False))

if __name__ == "__main__":
    df = load_dataset()
    plot_correlation_heatmap(df)
