"""Compare three fixed ideas and a combined rule on paired Titanic folds."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from investigations.group_cross_validation.run import travel_groups
from investigations.passenger_relationships.hybrid import Hybrid
from investigations.passenger_relationships.run import design, cross_fit, N, RESULTS
from test_v2 import passengers, pipe as logistic, y


def impute_age(base, train):
    frame = base.copy()
    reference = base.loc[train]
    by_class = reference.groupby(["Title", "Pclass"]).Age.median()
    estimates = by_class.reindex(pd.MultiIndex.from_frame(base[["Title", "Pclass"]]))
    estimates.index = frame.index
    frame["Age"] = (base.Age.fillna(estimates)
                    .fillna(base.Title.map(reference.groupby("Title").Age.median()))
                    .fillna(reference.Age.median()))
    return frame


def consensus(groups, eligible, train, targets, labels):
    """Return -1 for no decision. Only training passengers supply outcomes."""
    if np.intersect1d(train, targets).size:
        raise ValueError("Overlapping targets and donors")
    donors = train[eligible[train]]
    size = np.bincount(groups[donors], minlength=len(groups))
    survived = np.bincount(groups[donors], weights=labels.loc[donors], minlength=len(groups))
    count, total = size[groups[targets]], survived[groups[targets]]
    unanimous = eligible[targets] & (count > 0) & ((total == 0) | (total == count))
    return np.where(unanimous, (total > 0).astype(int), -1)


class Comparison(Hybrid):
    def __init__(self):
        super().__init__()
        self.groups = travel_groups(passengers)
        self.eligible = ((passengers.Sex == "female") | (passengers.Title == "Master")).to_numpy()

    def components(self, t, v, labels):
        def prob(model, data):
            model.fit(data.loc[t], labels.loc[t])
            return model.predict_proba(data.loc[v])[:, 1]

        base = prob(clone(logistic), self.base)
        encoded = cross_fit(self.links, t, v, labels)
        known = encoded.loc[v, "FamilyKnown"].to_numpy() > 0

        def branch(flags, boost):
            return prob(*design(self.base, self.roles, self.interactions, encoded, flags, boost))

        regularized = branch("R", True)
        hybrid = np.where(known, branch("S", False), regularized) if known.any() else regularized
        decision = consensus(self.groups, self.eligible, t, v, labels)
        return base, hybrid, decision

    def predictions(self, t, v, labels):
        base, hybrid, decision = self.components(t, v, labels)
        data = impute_age(self.base, t)
        age = clone(logistic).fit(data.loc[t], labels.loc[t]).predict_proba(data.loc[v])[:, 1]
        result = pd.DataFrame(dict(v2=base, v6=hybrid, age=age, blend=(base + hybrid) / 2),
                              index=v).gt(.5).astype(int)
        for source, name in [("v2", "consensus"), ("blend", "combined")]:
            result[name] = np.where(decision >= 0, decision, result[source])
        return result, decision


def evaluate(model, method, seed, fold, t, v):
    predicted, decision = model.predictions(t, v, y.loc[t])
    if method == "grouped" and ((decision >= 0).any() or
                                np.intersect1d(model.groups[t], model.groups[v]).size):
        raise ValueError("Grouped validation overlaps training")
    correct = predicted.eq(y.loc[v], axis=0)
    rows = []
    for name in predicted:
        ref = "blend" if name == "combined" else "v2"
        rows.append(dict(method=method, seed=seed, fold=fold, variant=name, n=len(v),
                         accuracy=correct[name].mean(), vs_v2_pp=100*(correct[name].mean()-correct.v2.mean()),
                         vs_v6_pp=100*(correct[name].mean()-correct.v6.mean()),
                         reference=ref, fixes=(correct[name] & ~correct[ref]).sum(),
                         regressions=(~correct[name] & correct[ref]).sum(),
                         eligible_consensus=(decision >= 0).sum()))
    changed = predicted.combined != predicted.blend
    audit = predicted.loc[changed, ["blend", "combined"]].copy()
    audit["PassengerId"] = passengers.loc[audit.index, "PassengerId"]
    audit["seed"] = seed
    audit["fold"] = fold
    audit["actual"] = y.loc[audit.index]
    return rows, audit


def run():
    model = Comparison()
    work = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = model.groups[:N] if method == "grouped" else None
        for seed in range(57, 67):
            cv = cls(5, shuffle=True, random_state=seed)
            for fold, (t, v) in enumerate(cv.split(model.base.iloc[:N], y, groups), 1):
                work.append(delayed(evaluate)(model, method, seed, fold, t, v))
    batches = Parallel(n_jobs=4)(work)
    folds = pd.DataFrame(row for batch, _ in batches for row in batch)
    changes = pd.concat([audit for _, audit in batches])
    changes.to_csv(RESULTS / "three_ideas_overrides.csv", index=False)
    folds["phase"] = np.where(folds.seed < 62, "screen", "repeat")
    folds.to_csv(RESULTS / "three_ideas_folds.csv", index=False)
    by = ["phase", "method", "variant"]
    summary = folds.groupby(by).agg(accuracy=("accuracy","mean"), vs_v2_pp=("vs_v2_pp","mean"),
                                    vs_v6_pp=("vs_v6_pp","mean"), reference=("reference","first"),
                                    fixes=("fixes","sum"), regressions=("regressions","sum"))
    for ref in ["v2", "v6"]:
        delta = folds.groupby(by + ["seed"])["vs_"+ref+"_pp"].mean()
        summary["wins_"+ref] = (delta > 1e-10).groupby(level=by).sum()
    summary.to_csv(RESULTS / "three_ideas_summary.csv")
    print(summary.round(4).to_string())
    predictions, decision = model.predictions(np.arange(N), np.arange(N, len(passengers)), y)
    predictions.insert(0, "PassengerId", passengers.PassengerId.loc[predictions.index])
    for name in ["v2", "v6"]:
        ref = pd.read_csv(RESULTS / f"submission_{name}.csv")
        np.testing.assert_array_equal(predictions.PassengerId, ref.PassengerId)
        np.testing.assert_array_equal(predictions[name], ref.Survived)
    predictions["group_decision"] = decision
    predictions.to_csv(RESULTS / "three_ideas_predictions.csv", index=False)
    print("Consensus available", (decision >= 0).sum())


if __name__ == "__main__":
    run()
