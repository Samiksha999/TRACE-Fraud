# TRACE-Fraud: Explainable Credit Card Fraud Detection

## Overview
TRACE-Fraud is a machine learning project for detecting fraudulent credit card transactions in a highly imbalanced dataset. It compares multiple classification models and uses explainability and visual analysis to examine model behaviour.

## Dataset
- Source: Kaggle — [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Records: 284,807 transactions
- Features: 30 input features
- Target: `Class` (0 = legitimate, 1 = fraud)
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Fraud prevalence: approximately 0.173%

The dataset contains a severe class imbalance, making accuracy alone an insufficient measure of model performance.

## Methodology
1. Load and validate the dataset.
2. Examine class distribution and data quality.
3. Split the data into stratified training and testing sets.
4. Train and evaluate Logistic Regression, Random Forest, and XGBoost.
5. Compare precision, recall, F1-score, ROC-AUC, and average precision.
6. Generate model comparison and feature correlation visualizations.
7. Use SHAP to interpret the XGBoost model's predictions.
8. Perform threshold analysis to examine classification behaviour at different decision thresholds.

## Model Performance

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.975528 | 0.060976 | 0.918367 | 0.114358 | 0.972083 | 0.718971 |
| Random Forest | 0.999508 | 0.960526 | 0.744898 | 0.839080 | 0.952099 | 0.859134 |
| XGBoost | 0.999579 | 0.930233 | 0.816327 | 0.869565 | 0.978269 | 0.876902 |

### Interpretation
- XGBoost achieved the highest F1-score and average precision among the evaluated models.
- Logistic Regression achieved the highest recall, but its precision was substantially lower.
- Random Forest achieved the highest precision.
- Model selection should consider the relative costs of false positives and false negatives, not accuracy alone.

## Visualizations

Generated figures are stored in `results/figures/`:

- `model_comparison.png` — comparison of model evaluation metrics.
- `shap_summary.png` — SHAP feature-importance summary for XGBoost.
- `feature_correlation.png` — feature correlation heatmap.

## Results and Reports

- `results/tables/model_comparison.csv` — model evaluation results.
- `reports/model_performance_report.md` — generated performance report.
- `results/figures/` — generated analysis figures.

## Reproducibility

The project uses Python and a virtual environment. Install the dependencies listed in `requirements.txt` before running the project scripts.

The dataset is not included in this repository. Download it from the Kaggle source above and place `creditcard.csv` in `data/raw/`.

## Limitations
- The dataset is highly imbalanced.
- Evaluation results depend on the selected train/test split and modelling configuration.
- False positives can inconvenience legitimate customers, while false negatives allow fraudulent transactions to pass undetected.
- SHAP explanations describe model behaviour; they do not establish causal relationships.
- Further validation on newer and independently collected transaction data would be needed before any real-world deployment.

## Disclaimer
This project is for educational and research purposes. It is not a production-ready financial fraud detection system.
