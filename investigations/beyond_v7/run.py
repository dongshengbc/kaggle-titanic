"""Three single changes to v7, compared on paired ordinary and grouped splits."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import SVC

from investigations.three_ideas.run import Comparison, N, RESULTS, passengers, logistic, y
from test_v2 import cat_cols

VARIANTS = ["ticket_prefix", "svm", "extra_trees"]


def prefix(ticket):
    return ticket.str.upper().str.replace("[^A-Z]", "", regex=True).replace("", "NUMERIC")


def predict(model, t, v, labels):
    base, hybrid, decision = model.components(t, v, labels)
    data = model.base.assign(TicketPrefix=prefix(passengers.Ticket))
    augmented = clone(logistic)
    augmented["prep"].transformers = [
        (name, step, cat_cols + ["TicketPrefix"] if name == "cat" else cols)
        for name, step, cols in augmented["prep"].transformers
    ]
    svm = CalibratedClassifierCV(
        clone(logistic).set_params(model=SVC(kernel="rbf", C=1.0)),
        cv=StratifiedKFold(3, shuffle=True, random_state=42), method="sigmoid")
    trees = clone(logistic).set_params(model=ExtraTreesClassifier(
        n_estimators=200, min_samples_leaf=4, random_state=42, n_jobs=1))

    def probability(estimator, frame):
        estimator.fit(frame.loc[t], labels.loc[t])
        return estimator.predict_proba(frame.loc[v])[:, 1]

    scores = pd.DataFrame({
        "v7": (base + hybrid) / 2,
        "ticket_prefix": (probability(augmented, data) + hybrid) / 2,
        "svm": (base + hybrid + probability(svm, model.base)) / 3,
        "extra_trees": (base + hybrid + probability(trees, model.base)) / 3,
    }, index=v)
    result = scores.gt(.5).astype(int)
    result.loc[decision >= 0, :] = decision[decision >= 0, None]
    result["PassengerId"] = passengers.loc[v, "PassengerId"]
    return result


def evaluate(model, method, seed, fold, t, v):
    result = predict(model, t, v, y.loc[t])
    return result.assign(method=method, seed=seed, fold=fold, actual=y.loc[v])


def summarize(oof):
    keys = ["method", "seed", "fold"]
    correct = oof[["v7"] + VARIANTS].eq(oof.actual, axis=0)
    folds = correct.groupby([oof[k] for k in keys]).mean()
    folds.to_csv(RESULTS / "beyond_v7_folds.csv")
    rows = []
    for method in ["ordinary", "grouped"]:
        for phase, seeds in [("initial", range(67, 72)), ("repeat", range(72, 77)),
                             ("overall", range(67, 77))]:
            part = folds.loc[method].loc[list(seeds)]
            per_seed = part.groupby(level="seed").mean()
            mask = oof.method.eq(method) & oof.seed.isin(seeds)
            ids = oof.loc[mask, "PassengerId"]
            for name in part:
                diff = per_seed[name] - per_seed.v7
                changes = correct.loc[mask, name].astype(int) - correct.loc[mask, "v7"].astype(int)
                net = changes.groupby(ids).sum()
                rows.append(dict(method=method, phase=phase, model=name,
                                 accuracy=part[name].mean(), delta_pp=100 * diff.mean(),
                                 wins=(diff > 1e-10).sum(), losses=(diff < -1e-10).sum(),
                                 fixes=(changes > 0).sum(), regressions=(changes < 0).sum(),
                                 passengers_helped=(net > 0).sum(), passengers_hurt=(net < 0).sum()))
    return pd.DataFrame(rows)


def run():
    model = Comparison()
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = model.groups[:N] if method == "grouped" else None
        for seed in range(67, 77):
            splitter = cls(5, shuffle=True, random_state=seed)
            for fold, (t, v) in enumerate(splitter.split(model.base.iloc[:N], y, groups), 1):
                if groups is not None and np.intersect1d(groups[t], groups[v]).size:
                    raise ValueError("Overlapping travel groups")
                jobs.append(delayed(evaluate)(model, method, seed, fold, t, v))
    oof = pd.concat(Parallel(n_jobs=4)(jobs), ignore_index=True)
    if len(oof) != 20*N or oof.duplicated(["method","seed","PassengerId"]).any():
        raise ValueError("Unexpected validation coverage")
    summary = summarize(oof)
    summary.to_csv(RESULTS / "beyond_v7_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
    test = predict(model, np.arange(N), np.arange(N, len(passengers)), y)
    saved = pd.read_csv(RESULTS / "submission_v7.csv")
    np.testing.assert_array_equal(test.PassengerId, saved.PassengerId)
    np.testing.assert_array_equal(test.v7, saved.Survived)
    test[["PassengerId", "v7"] + VARIANTS].to_csv(RESULTS / "beyond_v7_predictions.csv", index=False)
    print(test[VARIANTS].ne(test.v7, axis=0).sum())


if __name__ == "__main__":
    run()
