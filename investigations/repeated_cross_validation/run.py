"""Compare the Titanic baselines on five matched repetitions of five-fold CV."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from test_v2 import X, boosting as gradient_boosting, pipe as logistic_regression, y

MODELS = {"Gradient Boosting": gradient_boosting, "Logistic Regression": logistic_regression}


def evaluate():
    rows = []
    for seed in range(42, 47):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y))
        for name, model in MODELS.items():
            scores = cross_validate(
                model, X, y, cv=splits, scoring="accuracy",
                return_train_score=True, error_score="raise",
            )
            for fold, (train, valid) in enumerate(zip(scores["train_score"], scores["test_score"]), 1):
                rows.append({
                    "model": name,
                    "split_method": "StratifiedKFold",
                    "seed": seed,
                    "fold": fold,
                    "train_accuracy": train,
                    "validation_accuracy": valid,
                    "gap_pp": 100 * (train - valid),
                })
    return pd.DataFrame(rows)


def summarize(folds):
    summary = folds.groupby(["seed", "model"]).agg(
        train_accuracy=("train_accuracy", "mean"),
        validation_accuracy=("validation_accuracy", "mean"),
        validation_std=("validation_accuracy", lambda values: values.std(ddof=0)),
        gap_pp=("gap_pp", "mean"),
    )
    paired = folds.pivot(index=["seed", "fold"], columns="model", values="validation_accuracy")
    delta = 100 * (paired["Gradient Boosting"] - paired["Logistic Regression"])
    paired["difference_pp"] = delta
    comparisons = pd.DataFrame({
        "mean_difference_pp": delta.groupby(level="seed").mean(),
        "boosting_wins": (delta > 0).groupby(level="seed").sum(),
        "logistic_wins": (delta < 0).groupby(level="seed").sum(),
        "ties": (delta == 0).groupby(level="seed").sum(),
    })
    return summary, paired, comparisons


if __name__ == "__main__":
    folds = evaluate()
    summary, paired, comparisons = summarize(folds)
    results = Path("results")
    folds.to_csv(results / "repeated_cross_validation_folds.csv", index=False)
    paired.to_csv(results / "repeated_cross_validation_pairs.csv")
    summary.to_csv(results / "repeated_cross_validation_summary.csv")
    print(summary.to_string())
    print(comparisons.to_string())
    print(summary.groupby(level="model").mean().to_string())
    print(comparisons["mean_difference_pp"].agg(["mean", "min", "max"]))
