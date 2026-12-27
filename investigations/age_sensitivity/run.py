"""Local sensitivity check for historical ages. Never overwrite Kaggle inputs."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from investigations.five_ideas.run import Experiment, categories, augmented, passengers, y, N, RESULTS
from investigations.passenger_relationships.identify_relationships import graph
from investigations.passenger_relationships.relationship_features import features


def with_ages(ages):
    p = passengers.copy()
    if not ages.index.is_unique or not ages.dropna().between(0, 110).all():
        raise ValueError("Check reference ages")
    p["Age"] = p.Age.fillna(p.PassengerId.map(ages))
    model = Experiment()
    model.base = model.base.assign(Age=p.Age)
    model.links = graph(p)
    model.roles, model.interactions = features(p, model.links)
    model.extras = categories(p)
    return model


def predict(model, t, v):
    _, hybrid, decision = model.components(t, v, y.loc[t])
    extra = model.extras["party"].join(model.extras["port"]).join(model.extras["cabin"])
    estimator, data = augmented(model.base, extra)
    estimator.fit(data.loc[t], y.loc[t])
    prob = estimator.predict_proba(data.loc[v])[:, 1]
    return np.where(decision >= 0, decision, (prob + hybrid)/2 > .5)


def fold(models, t, v, method, seed, i):
    if method == "grouped" and np.intersect1d(models["v8"].groups[t], models["v8"].groups[v]).size:
        raise ValueError("Group overlap")
    out = {"method": method, "seed": seed, "fold": i}
    missing = passengers.Age.iloc[v].isna().to_numpy()
    out["missing_n"] = missing.sum()
    for name, model in models.items():
        correct = predict(model, t, v) == y.loc[v].to_numpy()
        out[name] = correct.mean()
        out[name + "_missing_correct"] = correct[missing].sum()
    return out


def run(ages):
    extra = pd.Series({348: 34., 558: 45.})
    complete = pd.concat([ages, extra])
    missing_ids = passengers.loc[passengers.Age.isna(), "PassengerId"]
    if not complete.index.isin(missing_ids).all():
        raise ValueError("Only missing ages can be supplemented")
    models = {"v8": Experiment(), "historical": with_ages(ages), "supplemented": with_ages(complete)}
    pd.DataFrame({"PassengerId": missing_ids, "AgeHistorical": missing_ids.map(complete),
                  "source": np.select([missing_ids.isin(ages.index), missing_ids.isin(extra.index)],
                                      ["Titanic Extended", "Encyclopedia Titanica"], "unresolved")
                  }).to_csv(RESULTS / "age_sensitivity_lookup.csv", index=False)
    test = np.arange(N, len(passengers))
    predictions = {name: predict(model, np.arange(N), test) for name, model in models.items()}
    np.testing.assert_array_equal(predictions["v8"], pd.read_csv(RESULTS / "five_ideas_candidate.csv").Survived)
    print("Test changes", (predictions["v8"] != predictions["historical"]).sum())
    print("With supplements", (predictions["v8"] != predictions["supplemented"]).sum())
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = models["v8"].groups[:N] if method == "grouped" else None
        for seed in range(97,107):
            cv = cls(5, shuffle=True, random_state=seed)
            for i, (t, v) in enumerate(cv.split(passengers.iloc[:N], y, groups), 1):
                jobs.append(delayed(fold)(models, t, v, method, seed, i))
    scores = pd.DataFrame(Parallel(n_jobs=4)(jobs))
    ref = pd.read_csv(RESULTS / "five_ideas_confirmation_folds.csv")
    keys = ["method", "seed", "fold"]
    np.testing.assert_allclose(scores.set_index(keys).sort_index().v8,
                               ref.set_index(keys).sort_index().three)
    scores.to_csv(RESULTS / "age_sensitivity_folds.csv", index=False)
    print(scores.groupby("method")[list(models)].mean())
    print(scores.groupby("method")[["missing_n","v8_missing_correct","historical_missing_correct","supplemented_missing_correct"]].sum())


if __name__ == "__main__":
    lookup = pd.read_csv(RESULTS / "missing_ages_lookup.csv", usecols=["PassengerId", "AgeHistorical"])
    run(lookup.set_index("PassengerId").AgeHistorical)
