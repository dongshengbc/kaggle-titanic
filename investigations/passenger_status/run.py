"""Test status proxies as additions to the logistic half of proposed v8."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from investigations.five_ideas.run import Experiment, augmented, N, RESULTS, passengers, y

STATUS = {
    "Jonkheer": "noble_or_style", "the Countess": "noble_or_style",
    "Lady": "noble_or_style", "Sir": "noble_or_style",
    "Don": "courtesy", "Dona": "courtesy", "Rev": "clergy", "Dr": "doctor",
    "Capt": "officer", "Col": "officer", "Major": "officer",
}
NAMES = ["v8", "titles", "fare_position", "accommodation", "all_proxies"]


def proxies(p, train):
    # Compare each row only to positive fares from this fold's training rows.
    price = p.FarePerPerson
    position = pd.Series("unavailable", index=p.index)
    for cls in (1, 2, 3):
        in_class = p.Pclass.eq(cls) & price.gt(0)
        ref = price.loc[train][in_class.loc[train]]
        if len(ref):
            q1, q3 = ref.quantile([.25, .75])
            position.loc[in_class] = "middle"
            position.loc[in_class & price.lt(q1)] = "lower"
            position.loc[in_class & price.gt(q3)] = "upper"
    # Multiple listed cabins and different surnames describe the booking only.
    # Neither is evidence that any individual paid the fare or hired a servant.
    rooms = p.Cabin.str.split().str.len()
    surnames = p.Name.str.split(",").str[0].str.strip().str.casefold()
    mixed = surnames.groupby(p.Ticket).transform("nunique").gt(1)
    return pd.DataFrame({
        "TitleCategory": p.Title.map(STATUS).fillna("other"),
        "FarePosition": p.Pclass.astype(str) + "-" + position,
        "RoomsListed": np.select([rooms.eq(1), rooms.gt(1)], ["one", "multiple"], default="unknown"),
        "MixedSurnameTicket": p.Pclass.astype(str) + "-" + mixed.astype(str),
    })


def predict(model, t, v, labels):
    _, hybrid, decision = model.components(t, v, labels)
    extra = model.extras["party"].join(model.extras["port"]).join(model.extras["cabin"])
    status = proxies(passengers, t)
    variants = [[], ["TitleCategory"], ["FarePosition"], ["RoomsListed", "MixedSurnameTicket"],
                list(status.columns)]
    output = pd.DataFrame(index=v)
    for name, cols in zip(NAMES, variants, strict=True):
        pipeline, data = augmented(model.base, extra.join(status[cols]))
        pipeline.fit(data.loc[t], labels.loc[t])
        logistic = pipeline.predict_proba(data.loc[v])[:, 1]
        output[name] = np.where(decision >= 0, decision, (logistic + hybrid) / 2 > .5)
    return output


def fold(model, t, v, method, seed, i):
    pred = predict(model, t, v, y.loc[t])
    correct = pred.eq(y.loc[v], axis=0)
    return dict(method=method, seed=seed, fold=i, **correct.mean().to_dict())


def run():
    model = Experiment()
    t, v = np.arange(N), np.arange(N, len(passengers))
    status = proxies(passengers, t)
    attributes = passengers[["PassengerId", "Pclass", "Title", "FarePerPerson"]].join(status)
    attributes["split"] = np.where(attributes.index < N, "train", "test")
    attributes.to_csv(RESULTS / "passenger_status_attributes.csv", index=False)
    for col in status:
        print(pd.crosstab(status[col], attributes.split))
    test = predict(model, t, v, y)
    sample = pd.read_csv(RESULTS / "five_ideas_candidate.csv")
    np.testing.assert_array_equal(passengers.loc[v, "PassengerId"], sample.PassengerId)
    np.testing.assert_array_equal(test.v8, sample.Survived)
    test.insert(0, "PassengerId", sample.PassengerId.to_numpy())
    test.to_csv(RESULTS / "passenger_status_predictions.csv", index=False)
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = model.groups[:N] if method == "grouped" else None
        for seed in range(97, 107):
            cv = cls(5, shuffle=True, random_state=seed)
            for i, (tr, va) in enumerate(cv.split(model.base.iloc[:N], y, groups), 1):
                if groups is not None and np.intersect1d(groups[tr], groups[va]).size:
                    raise ValueError("Overlapping groups")
                jobs.append(delayed(fold)(model, tr, va, method, seed, i))
    keys = ["method", "seed", "fold"]
    scores = pd.DataFrame(Parallel(n_jobs=2)(jobs)).set_index(keys).sort_index()
    baseline = pd.read_csv(RESULTS / "five_ideas_confirmation_folds.csv").set_index(keys).sort_index()
    pd.testing.assert_series_equal(scores.v8, baseline.three, check_names=False)
    scores.to_csv(RESULTS / "passenger_status_folds.csv")
    seeds = scores.groupby(level=["method", "seed"]).mean()
    rows = []
    for method, cohort in seeds.groupby(level="method"):
        for name in NAMES:
            d = 100 * (cohort[name] - cohort.v8)
            rows.append(dict(method=method, variant=name, accuracy=cohort[name].mean(),
                             delta_pp=d.mean(), wins=(d>1e-9).sum(), losses=(d < -1e-9).sum(),
                             test_changes=test[name].ne(test.v8).sum()))
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "passenger_status_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
