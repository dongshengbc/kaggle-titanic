"""Matched CatBoost and sex-specific fits with passenger-level error analysis."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from investigations.three_ideas.run import Comparison, N, RESULTS, passengers, logistic, y

MODELS = ["v7", "cat", "cat_blend", "separate", "separate_blend"]


def predict(model, t, v, labels):
    base, hybrid, decision = model.components(t, v, labels)
    cats = ["Pclass", "Title", "FamilyGroup", "Sex_num", "HasCabin"]
    data = model.base.copy()
    for col in cats:
        data[col] = data[col].astype("string").fillna("Unknown").astype(object)
    cat = CatBoostClassifier(iterations=150, depth=4, learning_rate=.05, l2_leaf_reg=5,
                             cat_features=cats, random_seed=42, verbose=False,
                             allow_writing_files=False, thread_count=1)
    cat.fit(data.loc[t], labels.loc[t])
    prob = cat.predict_proba(data.loc[v])[:, 1]
    sex = passengers.Sex_num.to_numpy()
    separate = np.full(len(v), np.nan)
    for value in [0, 1]:
        train = t[sex[t] == value]
        mask = sex[v] == value
        if mask.any():
            fitted = clone(logistic).fit(model.base.loc[train], labels.loc[train])
            separate[mask] = fitted.predict_proba(model.base.loc[v[mask]])[:, 1]
    if np.isnan(separate).any():
        raise ValueError("Missing prediction")
    scores = pd.DataFrame(dict(v7=(base+hybrid)/2, cat=prob, cat_blend=(prob+hybrid)/2,
                               separate=separate, separate_blend=(separate+hybrid)/2), index=v)
    pred = scores.gt(.5).astype(int)
    pred.loc[decision >= 0, :] = decision[decision >= 0, None]
    pred.insert(0, "PassengerId", passengers.loc[v,"PassengerId"])
    return pred.assign(consensus=decision >= 0)


def fold(model, t, v, method, seed, number):
    pred = predict(model, t, v, y.loc[t])
    if method == "grouped" and (pred.consensus.any() or
                                np.intersect1d(model.groups[t], model.groups[v]).size):
        raise ValueError("Travel group overlap")
    return pred.assign(method=method, seed=seed, fold=number, actual=y.loc[v])


def run():
    model = Comparison()
    test = predict(model, np.arange(N), np.arange(N, len(passengers)), y)
    saved = pd.read_csv(RESULTS / "submission_v7.csv")
    np.testing.assert_array_equal(test.PassengerId, saved.PassengerId)
    np.testing.assert_array_equal(test.v7, saved.Survived)
    test.to_csv(RESULTS / "v7_diagnostics_predictions.csv", index=False)
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = model.groups[:N] if method == "grouped" else None
        for seed in range(77, 87):
            cv = cls(5, shuffle=True, random_state=seed)
            for number, (t, v) in enumerate(cv.split(model.base.iloc[:N], y, groups), 1):
                jobs.append(delayed(fold)(model, t, v, method, seed, number))
    out = pd.concat(Parallel(n_jobs=4)(jobs), ignore_index=True)
    if len(out) != 20*N or out.duplicated(["method","seed","PassengerId"]).any():
        raise ValueError("Validation coverage")
    out.to_csv(RESULTS / "v7_diagnostics_oof.csv", index=False)
    correct = out[MODELS].eq(out.actual, axis=0)
    scores = correct.groupby([out.method, out.seed, out.fold]).mean()
    print(scores.groupby(level=0).mean().to_string())


if __name__ == "__main__":
    run()
