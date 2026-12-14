import pandas as pd

results = [
    {
        "Model": "Logistic Regression",
        "Precision": 0.060976,
        "Recall": 0.918367,
        "F1 Score": 0.114358,
        "ROC AUC": 0.972083,
        "Average Precision": 0.718971
    },
    {
        "Model": "Random Forest",
        "Precision": 0.960526,
        "Recall": 0.744898,
        "F1 Score": 0.839080,
        "ROC AUC": 0.952099,
        "Average Precision": 0.859134
    },
    {
        "Model": "XGBoost",
        "Precision": 0.930233,
        "Recall": 0.816327,
        "F1 Score": 0.869565,
        "ROC AUC": 0.978269,
        "Average Precision": 0.876902
    }
]

df = pd.DataFrame(results)
df.to_csv("results/tables/model_comparison.csv", index=False)

print("\n===== MODEL COMPARISON =====")
print(df.to_string(index=False))
print("\nSaved: results/tables/model_comparison.csv")
