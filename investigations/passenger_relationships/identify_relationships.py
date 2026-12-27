"""Directed edges point from a passenger to a source of information."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from investigations.feature_engineering.run import splits
from test_v2 import passengers, y

RESULTS = Path("results")
N = len(y)


def graph(frame):
    p = frame.reset_index(drop=True).copy()
    p["surname"] = p.Name.str.split(",").str[0].str.strip().str.casefold()
    p["ticket"] = p.Ticket.str.strip().replace("", np.nan)
    edges = {k: set() for k in ("Ticket", "Family", "Husband", "Wife", "Mother",
                               "Father", "Child", "Sibling")}

    def link(kind, i, j, reverse=None):
        edges[kind].add((i, j))
        edges[reverse or kind].add((j, i))

    for _, group in p.groupby("ticket"):
        for i, j in combinations(group.index, 2):
            link("Ticket", i, j)
    # Requiring a shared ticket prevents collisions between unrelated surnames.
    for _, g in p[p.surname.ne("")].groupby(["ticket", "surname", "Pclass"]):
        if len(g) < 2:
            continue
        family = g[g.FamilySize > 1]
        for i, j in combinations(family.index, 2):
            link("Family", i, j)
        adults = g[(g.SibSp > 0) & (g.Age.isna() | (g.Age >= 18))]
        men = adults[adults.Title == "Mr"]
        women = adults[adults.Title == "Mrs"]
        if len(men) == len(women) == 1:
            link("Husband", women.index[0], men.index[0], "Wife")
        relatives = g[g.Parch > 0]
        candidates = []
        for i, child in relatives[relatives.Age < 18].iterrows():
            for sex, role in (("male", "Father"), ("female", "Mother")):
                parents = relatives[(relatives.Sex == sex) & (relatives.Age >= 18)
                                    & (relatives.Age >= child.Age + 15)]
                if len(parents) == 1:
                    candidates.append((role, i, parents.index[0]))
        for role, i, j in candidates:
            if (sum(c[1] == i for c in candidates) <= p.at[i, "Parch"]
                    and sum(c[2] == j for c in candidates) <= p.at[j, "Parch"]):
                link(role, i, j, "Child")
    for parent in {i for i, _ in edges["Child"]}:
        kids = [j for i, j in edges["Child"] if i == parent]
        for i, j in combinations(kids, 2):
            if min(p.at[i, "SibSp"], p.at[j, "SibSp"]) >= len(kids) - 1:
                link("Sibling", i, j)
    return {k: csr_matrix((np.ones(len(v)), tuple(zip(*sorted(v))) if v else ([], [])),
                          shape=(len(p), len(p))) for k, v in edges.items()}


def audit(graph):
    # Residual correlations after adjusting each endpoint for demographics.
    p = passengers.iloc[:N]
    controls = pd.get_dummies(p[["Sex", "Pclass"]].astype(str), dtype=float)
    controls["Age"] = p.Age.fillna(0)
    controls["MissingAge"] = p.Age.isna().astype(int)
    folds = next(f for method, _, f in splits() if method == "grouped")
    prob = cross_val_predict(LogisticRegression(max_iter=1000), controls, y,
                             cv=folds, method="predict_proba")[:, 1]
    residual = y.to_numpy() - prob
    rows, links = [], []
    for kind, matrix in graph.items():
        i, j = matrix.nonzero()
        links.extend((kind, passengers.at[a, "PassengerId"], passengers.at[b, "PassengerId"])
                     for a, b in zip(i, j))
        train = matrix[:N, :N]
        a, b = train.nonzero()
        rows.append(dict(relation=kind, passengers=len(set(i)), labeled_arcs=len(a),
                         test_with_train_link=matrix[N:, :N].getnnz(axis=1).astype(bool).sum(),
                         residual_corr=pd.Series(residual[a]).corr(pd.Series(residual[b]))))
    pd.DataFrame(links, columns=["relation", "passenger_id", "relative_or_companion_id"]).to_csv(
        RESULTS / "passenger_relationships_edges.csv", index=False)
    audit = pd.DataFrame(rows)
    audit.to_csv(RESULTS / "passenger_relationships_coverage.csv", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    audit(graph(passengers))
