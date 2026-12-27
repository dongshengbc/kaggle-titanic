"""Confirm the frozen E/G routing rule and build a local v6 candidate."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from investigations.group_cross_validation.run import travel_groups
from make_submission import log_result
from test_v2 import passengers, feature_cols, y
from .run import design, features, cross_fit, graph, N, RESULTS


class Hybrid:
    def __init__(self):
        self.links = graph(passengers)
        self.roles, self.interactions = features(passengers, self.links)
        self.base = passengers[feature_cols]

    def predict(self, train, targets, compare=False):
        encoded = cross_fit(self.links, train, targets, y.iloc[train])
        known = encoded.loc[targets, "FamilyKnown"].to_numpy() > 0

        def fit_predict(flags, boost):
            model, data = design(self.base, self.roles, self.interactions, encoded, flags, boost)
            model.fit(data.loc[train], y.iloc[train])
            return model.predict(data.loc[targets])

        fallback = fit_predict("R", True)
        predictions = np.where(known, fit_predict("S", False), fallback) if known.any() else fallback
        result = pd.DataFrame({"hybrid": predictions, "roles_boost": fallback,
                               "known": known}, index=targets)
        if compare:
            result["v2"] = fit_predict("", False)
            result["regularized"] = fit_predict("", True)
        return result


def validate(model):
    groups = travel_groups(passengers)[:N]
    rows = []
    for method, splitter in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        for seed in range(47, 52):
            cv = splitter(5, shuffle=True, random_state=seed)
            group_ids = groups if method == "grouped" else None
            for fold, (t, v) in enumerate(cv.split(model.base.iloc[:N], y, group_ids), 1):
                pred = model.predict(t, v, compare=True)
                known = pred.pop("known")
                if method == "grouped" and (known.any() or np.intersect1d(groups[t], groups[v]).size):
                    raise ValueError("Grouped split has shared passengers or relatives")
                scores = pred.eq(y.iloc[v], axis=0).mean()
                rows.append(dict(method=method, seed=seed, fold=fold, n=len(v),
                                 known=int(known.sum()), **scores.to_dict()))
    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "passenger_relationships_fresh_folds.csv", index=False)
    print(folds.groupby(["method", "seed"])[["v2", "regularized", "roles_boost", "hybrid"]].mean())


def candidate(model):
    pred = model.predict(np.arange(N), np.arange(N, len(passengers)))
    output = passengers.iloc[N:][["PassengerId"]].copy()
    output["Survived"] = pred.hybrid
    output = output.reset_index(drop=True)
    sample = pd.read_csv("gender_submission.csv")
    if (not output.columns.equals(sample.columns) or not output.PassengerId.equals(sample.PassengerId)
            or not output.Survived.isin([0, 1]).all() or not output.PassengerId.is_unique):
        raise ValueError("Invalid candidate")
    path = RESULTS / "submission_v6.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), output)
    else:
        # Match the seed-42 convention of the existing submission log.
        scores = []
        for t, v in StratifiedKFold(5, shuffle=True, random_state=42).split(model.base.iloc[:N], y):
            scores.append((model.predict(t, v).hybrid == y.iloc[v]).mean())
        output.to_csv(path, index=False, mode="x")
        log_result(path, dict(model="Hybrid E/G", features="v2 + survival rates if family known else boosted roles",
                              cv_mean=f"{np.mean(scores):.5f}", cv_std=f"{np.std(scores):.5f}"))
    print(path, len(output), "known family", pred.known.sum())


if __name__ == "__main__":
    model = Hybrid()
    validate(model)
    candidate(model)
