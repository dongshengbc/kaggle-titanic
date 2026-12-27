"""Compare logistic regression variants on identical ordinary and grouped folds."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from investigations.group_cross_validation.run import travel_groups
from test_v2 import X, passengers, y
from .features import FEATURES, build


def splits():
    groups = travel_groups(passengers)[:len(y)]
    for seed in range(42, 47):
        ordinary = StratifiedKFold(5, shuffle=True, random_state=seed)
        grouped = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        yield "ordinary", seed, list(ordinary.split(X, y))
        yield "grouped", seed, list(grouped.split(X, y, groups))


def evaluate(variants, partitions):
    rows = []
    for extras in variants:
        model, data, _ = build(extras)
        for method, seed, folds in partitions:
            scores = cross_validate(model, data, y, cv=folds, scoring="accuracy",
                                    return_train_score=True, error_score="raise")
            for i, (train, valid) in enumerate(zip(scores["train_score"], scores["test_score"]), 1):
                rows.append(dict(features="+".join(extras) or "baseline", method=method,
                                 seed=seed, fold=i, train=train, validation=valid,
                                 gap_pp=100 * (train - valid)))
    return pd.DataFrame(rows)


def summarize(rows):
    keys = ["method", "seed", "fold"]
    baseline = rows[rows.features == "baseline"].set_index(keys).validation
    folds = rows.join(baseline.rename("baseline"), on=keys, validate="many_to_one")
    folds["change_pp"] = 100 * (folds.validation - folds.baseline)
    by = ["features", "method"]
    summary = folds.groupby(by).agg(train=("train", "mean"), validation=("validation", "mean"),
                                    gap_pp=("gap_pp", "mean"), change_pp=("change_pp", "mean"),
                                    fold_std=("validation", "std"))
    seeds = folds.groupby(by + ["seed"]).change_pp.mean().groupby(level=by)
    summary["seed_delta_std_pp"] = seeds.std()
    summary["seeds_improved"] = seeds.apply(lambda values: (values > 0).sum())
    return folds, summary


if __name__ == "__main__":
    partitions = list(splits())
    singles = evaluate([()] + [(f,) for f in FEATURES], partitions)
    combinations = [("TicketGroupSize", "SexClass"), ("Deck", "Embarked"),
                    ("Embarked", "SexClass"), ("Deck", "Embarked", "SexClass"), FEATURES]
    combined = evaluate(combinations, partitions)
    folds, summary = summarize(pd.concat([singles, combined], ignore_index=True))
    results = Path("results")
    folds.to_csv(results / "feature_engineering_folds.csv", index=False)
    summary.to_csv(results / "feature_engineering_summary.csv")
    print(summary.to_string())
