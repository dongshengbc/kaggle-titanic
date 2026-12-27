"""Compare training and validation accuracy on the original Titanic folds."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from test_v2 import X, boosting, pipe, y


def evaluate():
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(X, y))
    rows = []
    for name, model, expected in [
        ("Gradient Boosting", boosting, "84.96%"),
        ("Logistic Regression", pipe, "82.71%"),
    ]:
        scores = cross_validate(
            model, X, y, cv=folds, scoring="accuracy",
            return_train_score=True, error_score="raise",
        )
        actual = f"{scores['test_score'].mean():.2%}"
        if actual != expected:
            raise ValueError(f"{name} expected {expected} validation accuracy, got {actual}")
        for fold, (train, valid) in enumerate(zip(scores["train_score"], scores["test_score"]), 1):
            rows.append({
                "model": name,
                "split_method": "StratifiedKFold",
                "seed": cv.random_state,
                "fold": fold,
                "train_accuracy": train,
                "validation_accuracy": valid,
                "gap_pp": 100 * (train - valid),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = evaluate()
    results.to_csv(Path("results") / "overfitting_investigation_folds.csv", index=False)
    print(results.groupby("model")[["train_accuracy", "validation_accuracy", "gap_pp", "fold", "seed"]].mean())
