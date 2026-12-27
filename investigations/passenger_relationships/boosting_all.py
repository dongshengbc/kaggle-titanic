"""Fit a single regularized booster with all feature groups, including known family outcomes."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from investigations.feature_engineering.features import NUMERIC, CATEGORICAL, engineered_features
from investigations.group_cross_validation.run import travel_groups
from test_v2 import passengers, feature_cols, y
from .identify_relationships import graph, N, RESULTS
from .relationship_features import features
from .survival_encoding import cross_fit
from .run import design


class AllFeatures:
    def __init__(self):
        self.links = graph(passengers)
        roles, interactions = features(passengers, self.links)
        extras = engineered_features()
        self.base = passengers[feature_cols]
        self.numeric = pd.concat([roles, extras[list(NUMERIC)]], axis=1)
        self.categorical = pd.concat([interactions, extras[list(CATEGORICAL)]], axis=1)
        self.groups = {"baseline": feature_cols, "roles": roles.columns,
                       "interactions": interactions.columns, "engineered": extras.columns}

    def fit_predict(self, train, targets):
        encoded = cross_fit(self.links, train, targets, y.iloc[train])
        self.groups["survival"] = encoded.columns
        model, data = design(self.base, self.numeric, self.categorical, encoded, "RIS", True)
        model.fit(data.loc[train], y.iloc[train])
        return model, model.predict(data.loc[targets])


def audit(model, groups):
    """Map every fitted input back through one-hot encoding and count actual splits."""
    prep, trees = model["prep"], model["model"]
    numeric, categorical = [cols for _, _, cols in prep.transformers_]
    encoder = prep.named_transformers_["cat"]["ohe"]
    sources = list(numeric) + [col for col, levels in zip(categorical, encoder.categories_)
                               for _ in levels]
    expected = {col: group for group, columns in groups.items() for col in columns}
    if (len(sources) != trees.n_features_in_ or set(sources) != set(expected)
            or len(expected) != 48 or model.feature_names_in_.size != 48):
        raise ValueError("Feature coverage changed")
    nodes = np.concatenate([tree.tree_.feature for tree in trees.estimators_[:, 0]])
    counts = np.bincount(nodes[nodes >= 0], minlength=len(sources))
    table = pd.DataFrame(dict(feature=sources, splits=counts, importance=trees.feature_importances_))
    report = table.groupby("feature", sort=False).agg(columns=("feature", "size"),
                                                       splits=("splits", "sum"),
                                                       importance=("importance", "sum"))
    report.insert(0, "group", report.index.map(expected))
    return report


def full_fit(builder):
    model, predictions = builder.fit_predict(np.arange(N), np.arange(N, len(passengers)))
    report = audit(model, builder.groups)
    candidate = passengers.iloc[N:][["PassengerId"]].reset_index(drop=True)
    candidate["Survived"] = predictions
    sample = pd.read_csv("gender_submission.csv")
    if (not candidate.columns.equals(sample.columns) or not candidate.PassengerId.equals(sample.PassengerId)
            or not candidate.Survived.isin([0, 1]).all()):
        raise ValueError("Invalid prediction format")
    return candidate, report


def submission_with_metrics():
    """Use the same seed-42 ordinary CV convention as the submission log."""
    builder = AllFeatures()
    candidate, report = full_fit(builder)
    folds = validate(builder, seeds=[42], ordinary_only=True)
    scores = folds.boosting_all
    return candidate, dict(model="GradientBoostingClassifier(min_samples_leaf=10, random_state=42)",
                           features=" ".join(report.index), cv_mean=f"{scores.mean():.5f}",
                           cv_std=f"{scores.std(ddof=0):.5f}")


def validate(builder, seeds=range(47, 52), ordinary_only=False):
    groups = travel_groups(passengers)[:N]
    rows = []
    for seed in seeds:
        for method, splitter in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
            if ordinary_only and method == "grouped":
                continue
            cv = splitter(5, shuffle=True, random_state=seed)
            ids = groups if method == "grouped" else None
            for fold, (t, v) in enumerate(cv.split(builder.base.iloc[:N], y, ids), 1):
                model, pred = builder.fit_predict(t, v)
                audit(model, builder.groups)
                known = builder.links["Family"][v][:, t].getnnz(axis=1) > 0
                if method == "grouped" and (known.any() or np.intersect1d(groups[t], groups[v]).size):
                    raise ValueError("Grouped folds overlap")
                rows.append(dict(method=method, seed=seed, fold=fold, known=int(known.sum()),
                                 n=len(v), boosting_all=(pred == y.iloc[v]).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    builder = AllFeatures()
    candidate, report = full_fit(builder)
    report.to_csv(RESULTS / "boosting_all_features_audit.csv")
    candidate.to_csv(RESULTS / "boosting_all_features_predictions.csv", index=False)
    ref = pd.read_csv(RESULTS / "passenger_relationships_fresh_folds.csv")
    scores = validate(builder).merge(ref, on=["method", "seed", "fold", "known", "n"],
                                     validate="one_to_one")
    if len(scores) != 50:
        raise ValueError("Missing baseline folds")
    scores.to_csv(RESULTS / "boosting_all_features_folds.csv", index=False)
    print(scores.groupby("method")[["boosting_all", "hybrid", "roles_boost", "v2"]].mean())
