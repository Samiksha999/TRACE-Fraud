from sklearn.model_selection import train_test_split


def split_dataset(
    df,
    target_column="Class",
    test_size=0.2,
    random_state=42
):
    """Split dataset into stratified training and testing sets."""

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    if y.nunique() != 2:
        raise ValueError("Expected a binary classification target.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print("Dataset split successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Training fraud cases: {int(y_train.sum())}")
    print(f"Testing fraud cases: {int(y_test.sum())}")

    return X_train, X_test, y_train, y_test
