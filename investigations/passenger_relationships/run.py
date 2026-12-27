"""Matched comparisons of passenger relationship features."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from investigations.feature_engineering.run import splits
from test_v2 import X, boosting, cat_cols, num_cols, passengers, pipe as logistic, y
from .identify_relationships import N, RESULTS, graph
from .relationship_features import features
from .survival_encoding import cross_fit

VARIANTS = {"A": "", "B": "R", "C": "I", "D": "RI", "E": "S", "F": "RIS"}


def design(base, roles, interactions, encoded, flags, use_boosting=False):
    numeric, categorical = list(num_cols), list(cat_cols)
    blocks = [base]
    for key, block, columns in (("R", roles, numeric), ("I", interactions, categorical),
                                ("S", encoded, numeric)):
        if key in flags:
            blocks.append(block)
            columns.extend(block.columns)
    model = clone(boosting if use_boosting else logistic)
    if use_boosting:
        model.set_params(model__min_samples_leaf=10)
    model["prep"].transformers = [
        (name, transformer, {"num": numeric, "cat": categorical}[name])
        for name, transformer, _ in model["prep"].transformers
    ]
    return model, pd.concat(blocks, axis=1)


def evaluate():
    links = graph(passengers)
    roles, interactions = features(passengers, links)
    rows, cached = [], []

    def score(key, flags, method, seed, fold, t, v, encoded):
        model, data = design(X, roles.iloc[:N], interactions.iloc[:N], encoded, flags, key == "G")
        model.fit(data.iloc[t], y.iloc[t])
        train = model.score(data.iloc[t], y.iloc[t])
        correct = model.predict(data.iloc[v]) == y.iloc[v].to_numpy()
        known = encoded.loc[v, "FamilyKnown"].to_numpy() > 0
        rows.append(dict(variant=key, features=flags or "baseline", method=method, seed=seed,
                         fold=fold, train=train, validation=correct.mean(),
                         gap_pp=100 * (train - correct.mean()), known_n=known.sum(),
                         known_correct=correct[known].sum(), unknown_n=(~known).sum(),
                         unknown_correct=correct[~known].sum()))

    for method, seed, partitions in splits():
        for fold, (t, v) in enumerate(partitions, 1):
            encoded = cross_fit(links, t, v, y.iloc[t])
            if method == "grouped" and encoded.loc[v].filter(regex="Known$").to_numpy().any():
                raise ValueError("Known outcome in a held-out group")
            args = (method, seed, fold, t, v, encoded)
            cached.append(args)
            for key, flags in VARIANTS.items():
                score(key, flags, *args)
    # Exploratory choice, scored on the same folds, not a nested estimate.
    means = pd.DataFrame(rows).groupby(["variant", "method"]).validation.mean().unstack()
    best = means.mean(axis=1).idxmax()
    for args in cached:
        score("G", VARIANTS[best], *args)
    # Exploratory fallback uses disjoint cohorts already scored on the same folds.
    frame = pd.DataFrame(rows)
    keys = ["method", "seed", "fold"]
    known = frame[frame.variant == "E"].set_index(keys)
    fallback = frame[frame.variant == "G"].set_index(keys).copy()
    fallback["variant"] = "H"
    fallback["features"] = "E if known else G"
    fallback["known_correct"] = known.known_correct
    fallback["validation"] = ((fallback.known_correct + fallback.unknown_correct)
                              / (fallback.known_n + fallback.unknown_n))
    fallback[["train", "gap_pp"]] = np.nan
    return pd.concat([frame, fallback.reset_index()], ignore_index=True)


def summarize(folds):
    keys = ["method", "seed", "fold"]
    baseline = folds[folds.variant == "A"].set_index(keys).validation
    folds = folds.join(baseline.rename("baseline"), on=keys, validate="many_to_one")
    folds["delta_pp"] = 100 * (folds.validation - folds.baseline)
    by = ["variant", "features", "method"]
    grouped = folds.groupby(by)
    summary = grouped[["train", "validation", "gap_pp", "delta_pp"]].mean()
    summary["fold_std"] = grouped.validation.std()
    seed_scores = folds.groupby(by + ["seed"]).delta_pp.mean().groupby(level=by)
    summary["seeds_improved"] = seed_scores.apply(lambda x: (x > 0).sum())
    summary["seed_delta_std_pp"] = seed_scores.std()
    for cohort in ["known", "unknown"]:
        count = grouped[cohort + "_n"].sum()
        summary[cohort + "_n"] = count
        summary[cohort + "_accuracy"] = grouped[cohort + "_correct"].sum() / count.replace(0, np.nan)
    folds.to_csv(RESULTS / "passenger_relationships_folds.csv", index=False)
    summary.to_csv(RESULTS / "passenger_relationships_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    summarize(evaluate())
