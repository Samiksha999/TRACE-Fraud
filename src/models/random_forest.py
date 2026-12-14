from sklearn.ensemble import RandomForestClassifier


def build_random_forest(random_state=42):
    """Build a class-balanced Random Forest classifier."""

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1
    )

    return model


if __name__ == "__main__":
    model = build_random_forest()

    print("TRACE-Fraud Random Forest created successfully!")
    print(model)
