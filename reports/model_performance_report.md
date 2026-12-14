# TRACE-Fraud: Model Performance Report

## Dataset

- Dataset: Credit Card Fraud Detection (Kaggle)
- Total transactions: 284,807
- Fraud transactions: 492
- Class imbalance ratio: 577.88:1

## Model Comparison

| Model               |   Precision |   Recall |   F1 Score |   ROC AUC |   Average Precision |
|:--------------------|------------:|---------:|-----------:|----------:|--------------------:|
| Logistic Regression |    0.060976 | 0.918367 |   0.114358 |  0.972083 |            0.718971 |
| Random Forest       |    0.960526 | 0.744898 |   0.83908  |  0.952099 |            0.859134 |
| XGBoost             |    0.930233 | 0.816327 |   0.869565 |  0.978269 |            0.876902 |

## Best Performing Model

XGBoost achieved the highest F1 score: 0.8696.
Precision: 0.9302

Recall: 0.8163

## Explainability

SHAP analysis was performed to investigate feature contributions.

Report generated: 2026-12-14 16:16:33.124366
