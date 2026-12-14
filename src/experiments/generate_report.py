from pathlib import Path
import pandas as pd
from datetime import datetime

output = Path("reports")
output.mkdir(exist_ok=True)

results = pd.read_csv("results/tables/model_comparison.csv")

with open(output / "model_performance_report.md", "w", encoding="utf-8") as f:
    f.write("# TRACE-Fraud: Model Performance Report\n\n")
    f.write("## Dataset\n\n")
    f.write("- Dataset: Credit Card Fraud Detection (Kaggle)\n")
    f.write("- Total transactions: 284,807\n")
    f.write("- Fraud transactions: 492\n")
    f.write("- Class imbalance ratio: 577.88:1\n\n")

    f.write("## Model Comparison\n\n")
    f.write(results.to_markdown(index=False))
    f.write("\n\n## Best Performing Model\n\n")
    best = results.loc[results["F1 Score"].idxmax()]
    f.write(f"XGBoost achieved the highest F1 score: {best['F1 Score']:.4f}.\n")
    f.write(f"Precision: {best['Precision']:.4f}\n\n")
    f.write(f"Recall: {best['Recall']:.4f}\n\n")
    f.write("## Explainability\n\n")
    f.write("SHAP analysis was performed to investigate feature contributions.\n\n")
    f.write(f"Report generated: {datetime.now()}\n")

print("SUCCESS: Research report generated!")
print("Location: reports/model_performance_report.md")
