from xgboost import XGBClassifier


def build_xgboost(random_state=42):
    """Build an XGBoost classifier for fraud detection."""

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=1,
        random_state=random_state,
        n_jobs=-1
    )

    return model


if __name__ == "__main__":
    model = build_xgboost()

    print("TRACE-Fraud XGBoost model created successfully!")
    print(model)
