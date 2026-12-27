"""Compare the Titanic baselines on unseen ticket and family groups."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from investigations.repeated_cross_validation.run import MODELS, summarize
from test_v2 import X, passengers, y


def travel_groups(frame):
    """Connect ticket and family links transitively, including unlabeled passengers."""
    parent = list(range(len(frame)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(frame.itertuples()):
        ticket = str(row.Ticket).strip() if pd.notna(row.Ticket) else ""
        surname = row.Name.split(",")[0].strip().casefold() if pd.notna(row.Name) else ""
        keys = []
        if ticket:
            keys.append(("ticket", ticket))
        if surname and row.FamilySize > 1:
            keys.append(("family", surname, row.FamilySize))
        for key in keys:
            other = seen.setdefault(key, i)
            parent[root(i)] = root(other)
    return np.array([root(i) for i in range(len(frame))])


def evaluate(groups):
    rows = []
    for seed in range(42, 47):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y, groups))
        held_out = np.concatenate([v for _, v in splits])
        if not np.array_equal(np.sort(held_out), np.arange(len(y))):
            raise ValueError("Expected exactly one validation fold per passenger")
        for t, v in splits:
            if np.intersect1d(groups[t], groups[v]).size:
                raise ValueError("Travel group crosses fold boundary")
        for name, model in MODELS.items():
            scores = cross_validate(model, X, y, cv=splits, scoring="accuracy",
                                    return_train_score=True, error_score="raise")
            for i, (t, v) in enumerate(splits):
                train, valid = scores["train_score"][i], scores["test_score"][i]
                rows.append(dict(model=name, split_method="StratifiedGroupKFold",
                                 seed=seed, fold=i + 1, train_size=len(t), validation_size=len(v),
                                 train_survival=y.iloc[t].mean(), validation_survival=y.iloc[v].mean(),
                                 train_accuracy=train, validation_accuracy=valid,
                                 gap_pp=100 * (train - valid)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    groups = travel_groups(passengers)[:len(y)]
    folds = evaluate(groups)
    summary, paired, comparisons = summarize(folds)
    results = Path("results")
    ordinary = pd.read_csv(results / "repeated_cross_validation_summary.csv",
                           index_col=["seed", "model"])
    if not ordinary.index.equals(summary.index):
        raise ValueError("Expected matching ordinary CV seeds and models")
    summary["ordinary_accuracy"] = ordinary["validation_accuracy"]
    summary["change_pp"] = 100 * (summary.validation_accuracy - summary.ordinary_accuracy)
    folds.to_csv(results / "group_cross_validation_folds.csv", index=False)
    paired.to_csv(results / "group_cross_validation_pairs.csv")
    summary.to_csv(results / "group_cross_validation_summary.csv")
    print(len(np.unique(groups)), "groups")
    print(folds[["validation_size", "validation_survival"]].agg(["min", "max"]))
    print(summary.groupby(level="model").mean().to_string())
    print(comparisons.to_string())
