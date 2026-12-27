"""Secondary check of the three strongest additions on unused partitions."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from .run import Experiment, passengers, RESULTS, N, y

NAMES = ["v7", "cabin", "party", "port", "party_port", "three"]


def check(model, t, v, method, seed, fold):
    scores = model.compare(t, v, y.loc[t], combinations=True)
    if method == "grouped" and (np.intersect1d(model.groups[t], model.groups[v]).size
                                 or scores.consensus.any() or scores.known_family.any()):
        raise ValueError("Overlapping groups")
    return scores[["PassengerId", *NAMES]].assign(method=method, seed=seed, fold=fold, actual=y.loc[v])


def candidate(test):
    output = test[["PassengerId", "three"]].rename(columns={"three": "Survived"}).reset_index(drop=True)
    sample = pd.read_csv("gender_submission.csv")
    if (not output.columns.equals(sample.columns) or not output.PassengerId.equals(sample.PassengerId)
            or not output.Survived.isin([0, 1]).all()):
        raise ValueError("Unexpected submission format")
    return output


def run():
    model = Experiment()
    test = model.compare(np.arange(N), np.arange(N,len(passengers)), y, combinations=True)
    previous = pd.read_csv(RESULTS / "five_ideas_predictions.csv")
    pd.testing.assert_frame_equal(test[previous.columns].reset_index(drop=True), previous)
    test[["PassengerId", *NAMES]].to_csv(RESULTS / "five_ideas_confirmation_predictions.csv", index=False)
    print(test[NAMES].ne(test.v7, axis=0).sum())
    candidate(test).to_csv(RESULTS / "five_ideas_candidate.csv", index=False)
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        for seed in range(97, 107):
            groups = model.groups[:N] if method == "grouped" else None
            cv = cls(5, shuffle=True, random_state=seed)
            for fold, (t, v) in enumerate(cv.split(model.base.iloc[:N], y, groups), 1):
                jobs.append(delayed(check)(model, t, v, method, seed, fold))
    out = pd.concat(Parallel(n_jobs=4)(jobs), ignore_index=True)
    if len(out) != 20*N or out.duplicated(["method", "seed", "PassengerId"]).any():
        raise ValueError("Invalid coverage")
    correct = out[NAMES].eq(out.actual, axis=0)
    scores = correct.groupby([out.method, out.seed, out.fold]).mean()
    scores.to_csv(RESULTS / "five_ideas_confirmation_folds.csv")
    print(scores.groupby(level=0).mean().to_string())
    seed_scores = scores.groupby(level=[0,1]).mean()
    print(seed_scores.sub(seed_scores.v7,axis=0).gt(1e-9).groupby(level=0).sum())
    by = out.join(passengers.set_index("PassengerId")[["Sex","Pclass"]], on="PassengerId")
    cohort = correct.groupby([by.method, by.Sex, by.Pclass]).mean()
    cohort.to_csv(RESULTS / "five_ideas_confirmation_groups.csv")
    print(cohort.sub(cohort.v7, axis=0).mul(100).round(2).to_string())
    changed = out[NAMES].ne(out.v7, axis=0).any(axis=1)
    out.loc[changed].to_csv(RESULTS / "five_ideas_confirmation_changes.csv", index=False)


if __name__ == "__main__":
    run()
