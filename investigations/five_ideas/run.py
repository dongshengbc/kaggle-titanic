"""Five fixed changes to v7 on matched ordinary and travel-group splits."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer

from investigations.three_ideas.run import Comparison, N, RESULTS, passengers, logistic, y
from test_v2 import cat_cols

IDEAS = ["cabin", "party", "port", "curves", "family_weight"]
MODELS = ["v7"] + IDEAS


def categories(p):
    """Use manifest attributes only, excluding the target passenger from counts."""
    sex_class = p.Sex + "-" + p.Pclass.astype(str)
    cabin = p.Cabin.str.split().str[0]
    number = pd.to_numeric(cabin.str.extract(r"(\d+)", expand=False))
    parity = (number % 2).map({0: "even", 1: "odd"}).fillna("unknown")
    location = pd.DataFrame({
        "Deck": cabin.str[0].fillna("unknown"),
        "ParityBySex": p.Sex + "-" + parity,
        "CabinBand": pd.cut(number, [-1, 30, 60, 90, np.inf],
                            labels=["low", "mid", "high", "top"]).astype("string").fillna("unknown"),
    })
    children = (p.Age < 16) | (p.Age.isna() & p.Title.eq("Master"))
    women = p.Sex.eq("female") & ~children
    men = ~children & ~women
    companion = {}
    for key, flag in (("Children", children), ("Women", women), ("Men", men)):
        count = flag.groupby(p.Ticket).transform("sum") - flag.astype(int)
        companion[key] = p.Sex + "-" + count.clip(upper=2).astype(str)
    port = p.Embarked.fillna("unknown")
    return {"cabin": location, "party": pd.DataFrame(companion),
            "port": pd.DataFrame({"Port": port, "PortSexClass": port + "-" + sex_class})}


def augmented(base, extra):
    model = clone(logistic)
    model["prep"].transformers = [
        (k, step, cat_cols + list(extra.columns) if k == "cat" else cols)
        for k, step, cols in model["prep"].transformers
    ]
    return model, base.join(extra)


def curves(base):
    model = clone(logistic)
    data = base.assign(LogFare=np.log1p(base.FarePerPerson))
    # Keep linear terms and add smooth, fold-fitted corrections.
    model["prep"].transformers.append(("curves", make_pipeline(
        SimpleImputer(strategy="median"),
        SplineTransformer(n_knots=5, degree=3, include_bias=False)), ["Age", "LogFare"]))
    return model, data


class Experiment(Comparison):
    def __init__(self):
        super().__init__()
        self.extras = categories(passengers)

    def compare(self, t, v, labels, combinations=False):
        base, hybrid, decision = self.components(t, v, labels)
        family = self.links["Family"][v][:, t].getnnz(axis=1) > 0
        scores = {"v7": (base + hybrid)/2}
        extras = self.extras.copy()
        if combinations:
            extras["party_port"] = extras["party"].join(extras["port"])
            extras["three"] = extras["party_port"].join(extras["cabin"])
        for name in [*extras, "curves"]:
            model, data = (curves(self.base) if name == "curves"
                           else augmented(self.base, extras[name]))
            model.fit(data.loc[t], labels.loc[t])
            scores[name] = (model.predict_proba(data.loc[v])[:, 1] + hybrid)/2
        scores["family_weight"] = np.where(family, .25*base + .75*hybrid, scores["v7"])
        result = pd.DataFrame(scores, index=v).gt(.5).astype(int)
        result.loc[decision >= 0, :] = decision[decision >= 0, None]
        result.insert(0, "PassengerId", passengers.loc[v, "PassengerId"])
        return result.assign(known_family=family, consensus=decision >= 0)


def evaluate(model, method, seed, fold, t, v):
    out = model.compare(t, v, y.loc[t])
    if method == "grouped" and (out.known_family.any() or out.consensus.any()):
        raise ValueError("Held-out group has training outcomes")
    return out.assign(method=method, seed=seed, fold=fold, actual=y.loc[v])


def summarize(oof):
    keys = ["method", "seed", "fold"]
    correct = oof[MODELS].eq(oof.actual, axis=0)
    scores = correct.groupby([oof[k] for k in keys]).mean()
    scores.to_csv(RESULTS / "five_ideas_folds.csv")
    rows = []
    for method in ["ordinary", "grouped"]:
        per_seed = scores.loc[method].groupby(level="seed").mean()
        for name in MODELS:
            delta = 100 * (per_seed[name] - per_seed.v7)
            mask = oof.method.eq(method)
            diff = correct.loc[mask, name].astype(int) - correct.loc[mask, "v7"].astype(int)
            net = diff.groupby(oof.loc[mask, "PassengerId"]).sum()
            rows.append(dict(method=method, model=name, accuracy=per_seed[name].mean(),
                             first_pp=delta.loc[87:91].mean(), repeat_pp=delta.loc[92:96].mean(),
                             mean_pp=delta.mean(), wins=(delta>1e-9).sum(), losses=(delta < -1e-9).sum(),
                             fixes=(diff>0).sum(), regressions=(diff<0).sum(),
                             helped=(net>0).sum(), hurt=(net<0).sum()))
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "five_ideas_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
    meta = passengers.set_index("PassengerId")[["Sex","Pclass"]]
    by = oof.join(meta, on="PassengerId")
    groups = correct.groupby([by.method, by.Sex, by.Pclass]).mean()
    groups["passengers"] = by.groupby(["method","Sex","Pclass"]).PassengerId.nunique()
    groups.to_csv(RESULTS / "five_ideas_groups.csv")
    changed = oof[IDEAS].ne(oof.v7, axis=0).any(axis=1)
    oof.loc[changed].to_csv(RESULTS / "five_ideas_changes.csv", index=False)


def run():
    model = Experiment()
    test = model.compare(np.arange(N), np.arange(N,len(passengers)), y)
    ref = pd.read_csv(RESULTS / "submission_v7.csv")
    np.testing.assert_array_equal(test.PassengerId, ref.PassengerId)
    np.testing.assert_array_equal(test.v7, ref.Survived)
    test.to_csv(RESULTS / "five_ideas_predictions.csv", index=False)
    print(test[IDEAS].ne(test.v7, axis=0).sum(), flush=True)
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = model.groups[:N] if method == "grouped" else None
        for seed in range(87, 97):
            cv = cls(5, shuffle=True, random_state=seed)
            for fold, (t, v) in enumerate(cv.split(model.base.iloc[:N], y, groups), 1):
                if groups is not None and np.intersect1d(groups[t], groups[v]).size:
                    raise ValueError("Group overlap")
                jobs.append(delayed(evaluate)(model, method, seed, fold, t, v))
    oof = pd.concat(Parallel(n_jobs=4)(jobs), ignore_index=True)
    if len(oof) != 20*N or oof.duplicated(["method", "seed", "PassengerId"]).any():
        raise ValueError("Validation coverage")
    summarize(oof)


if __name__ == "__main__":
    run()
