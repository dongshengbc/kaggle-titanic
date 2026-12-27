"""Compare regularized gradient boosting with both original Titanic baselines."""
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from investigations.feature_engineering.run import splits
from test_v2 import X, boosting, pipe as logistic_regression, y


def models():
    yield "v1", boosting
    yield "v2", logistic_regression
    for depth, leaf in [(2, 1), (3, 10), (2, 10)]:
        yield f"depth{depth}_leaf{leaf}", clone(boosting).set_params(
            model__max_depth=depth, model__min_samples_leaf=leaf
        )
    yield "rate0.05", clone(boosting).set_params(model__learning_rate=0.05)


def evaluate():
    partitions = list(splits())
    rows = []
    for name, model in models():
        for method, seed, partitions_for_seed in partitions:
            scores = cross_validate(
                model, X, y, cv=partitions_for_seed, scoring="accuracy",
                return_train_score=True, error_score="raise",
            )
            for fold, (train, valid) in enumerate(zip(scores["train_score"], scores["test_score"]), 1):
                rows.append(dict(model=name, method=method, seed=seed, fold=fold,
                                 train=train, validation=valid, gap_pp=100 * (train - valid)))
    folds = pd.DataFrame(rows)
    keys = ["method", "seed", "fold"]
    for reference in ("v1", "v2"):
        baseline = folds[folds.model == reference].set_index(keys).validation
        folds[f"vs_{reference}_pp"] = 100 * (
            folds.validation - folds.join(baseline.rename("reference"), on=keys,
                                          validate="many_to_one").reference
        )
    return folds


def summarize(folds):
    by = ["method", "model"]
    metrics = ["train", "validation", "gap_pp", "vs_v1_pp", "vs_v2_pp"]
    seeds = folds.groupby(by + ["seed"])[metrics].mean()
    summary = seeds.groupby(level=by).mean()
    summary["validation_seed_std_pp"] = 100 * seeds.validation.groupby(level=by).std()
    for reference in ("v1", "v2"):
        delta = seeds[f"vs_{reference}_pp"]
        summary[f"seeds_above_{reference}"] = (delta > 0).groupby(level=by).sum()
    return seeds, summary


if __name__ == "__main__":
    folds = evaluate()
    seeds, summary = summarize(folds)
    for name, data in [("folds", folds), ("seeds", seeds.reset_index()),
                       ("summary", summary.reset_index())]:
        data.to_csv(Path("results") / f"gradient_boosting_regularization_{name}.csv", index=False)
    print(summary.to_string())
