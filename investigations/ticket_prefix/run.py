"""Prefix associations and paired ablation on the proposed v8 folds."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from investigations.five_ideas.run import Experiment, N, RESULTS, augmented, passengers, y


def normalize(tickets):
    # Strip only the final serial number. A/4 and A/5 remain separate.
    return (tickets.str.strip().str.replace(r"\d+$", "", regex=True).str.upper()
            .str.replace("[^A-Z0-9]", "", regex=True).replace("", "NUMERIC"))


def predict(model, train, valid, labels):
    _, hybrid, decision = model.components(train, valid, labels)
    extras = model.extras["party"].join(model.extras["port"]).join(model.extras["cabin"])
    prefix = normalize(passengers.Ticket)
    common = prefix.loc[train].value_counts()
    pooled = prefix.where(prefix.isin(common[common >= 10].index), "RARE")
    flag = prefix.where(prefix.isin(["NUMERIC", "LINE"]), "PREFIX")
    variants = {"v8": extras, "flag": extras.assign(Prefix=flag),
                "prefix": extras.assign(Prefix=prefix), "pooled": extras.assign(Prefix=pooled)}
    out = pd.DataFrame(index=valid)
    for name, frame in variants.items():
        pipe, data = augmented(model.base, frame)
        pipe.fit(data.loc[train], labels.loc[train])
        probability = pipe.predict_proba(data.loc[valid])[:, 1]
        if name == "v8":
            out["expected"] = probability
        out[name] = np.where(decision >= 0, decision, (probability + hybrid) > 1)
    return out


def fold(model, method, seed, i, train, valid):
    if method == "grouped" and np.intersect1d(model.groups[train], model.groups[valid]).size:
        raise ValueError("Travel groups overlap")
    return predict(model, train, valid, y.loc[train]).assign(method=method, seed=seed, fold=i)


def report(oof):
    if len(oof) != 20*N or oof.reset_index().duplicated(["method", "seed", "index"]).any():
        raise ValueError("Unexpected validation coverage")
    cols = ["v8", "flag", "prefix", "pooled"]
    correct = oof[cols].eq(y.loc[oof.index].to_numpy(), axis=0)
    scores = correct.groupby([oof.method, oof.seed, oof.fold]).mean()
    ref = pd.read_csv(RESULTS / "five_ideas_confirmation_folds.csv").set_index(["method", "seed", "fold"])
    np.testing.assert_allclose(scores.v8, ref.three.reindex(scores.index))
    scores.to_csv(RESULTS / "ticket_prefix_folds.csv")
    summary = []
    for method in ["ordinary", "grouped"]:
        means = scores.loc[method].groupby(level=0).mean()
        for name in cols:
            diff = 100 * (means[name] - means.v8)
            summary.append(dict(method=method, variant=name, accuracy=means[name].mean(),
                                change_pp=diff.mean(), wins=(diff > 1e-9).sum(),
                                losses=(diff < -1e-9).sum()))
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "ticket_prefix_summary.csv", index=False)
    print(summary.to_string(index=False))

    expected = oof.loc[oof.method == "grouped", "expected"].groupby(level=0).mean()
    p = passengers.assign(prefix=normalize(passengers.Ticket), survived=y,
                          expected=expected, first=passengers.Pclass.eq(1), female=passengers.Sex.eq("female"))
    p["train_ticket"] = p.Ticket.where(p.survived.notna())
    p["first"] = p["first"].where(p.survived.notna())
    p["female"] = p["female"].where(p.survived.notna())
    for key in ["prefix", "type"]:
        if key == "type":
            p[key] = p.prefix.where(p.prefix.isin(["LINE", "NUMERIC"]), "PREFIX")
        a = p.groupby(key).agg(train=("survived","count"), total=("Ticket","size"),
                               train_tickets=("train_ticket","nunique"), tickets=("Ticket","nunique"),
                               survived=("survived","sum"), raw=("survived","mean"),
                               expected=("expected","mean"), first=("first","mean"), female=("female","mean"))
        a["test"] = a.total - a.train
        a["residual_pp"] = 100 * (a.raw - a.expected)
        a = a.sort_values("total", ascending=False)
        a.to_csv(RESULTS / f"ticket_prefix_by_{key}.csv")
        print(a.head(10).round(4).to_string())


def run():
    m = Experiment()
    predictions = predict(m, np.arange(N), np.arange(N,len(passengers)), y).drop(columns="expected")
    predictions.insert(0, "PassengerId", passengers.loc[predictions.index, "PassengerId"])
    ref = pd.read_csv(RESULTS / "five_ideas_candidate.csv")
    np.testing.assert_array_equal(predictions.PassengerId, ref.PassengerId)
    np.testing.assert_array_equal(predictions.v8, ref.Survived)
    predictions.to_csv(RESULTS / "ticket_prefix_predictions.csv", index=False)
    print(predictions[["flag","prefix","pooled"]].ne(predictions.v8,axis=0).sum())
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        for seed in range(97,107):
            cv = cls(5, shuffle=True, random_state=seed)
            groups = m.groups[:N] if method == "grouped" else None
            for i,(t,v) in enumerate(cv.split(m.base.iloc[:N],y,groups),1):
                jobs.append(delayed(fold)(m,method,seed,i,t,v))
    report(pd.concat(Parallel(n_jobs=3)(jobs)))


if __name__ == "__main__":
    run()
