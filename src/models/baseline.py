from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline_model(random_state=42):
    """Build a scaled Logistic Regression baseline model."""

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state
        ))
    ])

    return model


if __name__ == "__main__":
    model = build_baseline_model()
    print("TRACE-Fraud baseline model created successfully!")
    print(model)
