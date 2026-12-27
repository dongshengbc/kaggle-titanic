"""Screen paired count/rate features and check the frozen choice on new seeds."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from investigations.group_cross_validation.run import travel_groups
from investigations.passenger_relationships.boosting_all import AllFeatures
from investigations.passenger_relationships.run import design, N, RESULTS
from investigations.passenger_relationships.hybrid import Hybrid
from investigations.passenger_relationships.survival_encoding import cross_fit
from test_v2 import passengers, y

RELATIONS = ("Ticket", "Family", "Husband", "Wife", "Mother", "Father", "Child", "Sibling")
# Keep all 32 non-outcome inputs fixed for the paired comparisons.
VARIANTS = {"no_survival": (), **{k: (k,) for k in RELATIONS},
            "ticket_family": ("Ticket", "Family"),
            "parents_children": ("Mother", "Father", "Child"),
            "spouses": ("Husband", "Wife"),
            "all": RELATIONS, "baseline": ()}


def fit(builder, encoded, train, valid, name):
    cols = [k + suffix for k in VARIANTS[name] for suffix in ("Known", "Rate")]
    flags = "" if name == "baseline" else "RIS"
    model, data = design(builder.base, builder.numeric, builder.categorical,
                         encoded[cols], flags, True)
    model.fit(data.loc[train], y.iloc[train])
    return model.predict(data.loc[valid]), model.n_features_in_


def evaluate_fold(builder, hybrid, names, method, seed, fold, t, v):
    encoded = cross_fit(builder.links, t, v, y.iloc[t])
    if method == "grouped" and encoded.loc[v].filter(regex="Known$").to_numpy().any():
        raise ValueError("Grouped fold contains known outcomes")
    predictions = {name: fit(builder, encoded, t, v, name) for name in names}
    if hybrid is not None:
        predictions["v6"] = (hybrid.predict(t, v).hybrid.to_numpy(), None)
    known = encoded.loc[v, "TicketKnown"].to_numpy() > 0
    rows = []
    for name, (pred, size) in predictions.items():
        correct = pred == y.iloc[v].to_numpy()
        rows.append(dict(method=method, seed=seed, fold=fold, variant=name, inputs=size,
                         accuracy=correct.mean(), connected=known.sum(), n=len(v),
                         connected_correct=correct[known].sum(), isolated_correct=correct[~known].sum()))
    return rows


def evaluate(builder, seeds, names, confirm=False):
    groups = travel_groups(passengers)[:N]
    hybrid = Hybrid() if confirm else None
    jobs = []
    for seed in seeds:
        for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
            splitter = cls(5, shuffle=True, random_state=seed)
            ids = groups if method == "grouped" else None
            for fold, (t, v) in enumerate(splitter.split(builder.base.iloc[:N], y, ids), 1):
                jobs.append(delayed(evaluate_fold)(builder, hybrid, names, method, seed, fold, t, v))
    results = Parallel(n_jobs=4, backend="loky", inner_max_num_threads=1)(jobs)
    return pd.DataFrame(row for batch in results for row in batch)


def select(screen):
    means = screen.groupby(["variant", "method"]).accuracy.mean().unstack()
    print(means.round(5), flush=True)
    return means.mean(axis=1).idxmax()


if __name__ == "__main__":
    builder = AllFeatures()
    screen = evaluate(builder, range(47, 52), list(VARIANTS))
    screen.to_csv(RESULTS / "boosting_selection_screen.csv", index=False)
    winner = select(screen)
    names = list(dict.fromkeys([winner, "all", "no_survival", "baseline"]))
    print("Frozen selection", winner, flush=True)
    check = evaluate(builder, range(52, 57), names, confirm=True)
    check.to_csv(RESULTS / "boosting_selection_check.csv", index=False)
    print(check.groupby(["variant", "method"]).accuracy.mean().unstack())
