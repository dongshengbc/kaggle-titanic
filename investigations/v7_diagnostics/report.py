"""Summarize held-out errors without using test outcomes."""
import pandas as pd
from .run import MODELS, RESULTS, passengers, N


def report():
    df = pd.read_csv(RESULTS / "v7_diagnostics_oof.csv")
    correct = df[MODELS].eq(df.actual, axis=0)
    folds = correct.groupby([df.method, df.seed, df.fold]).mean()
    rows = []
    for method in ["ordinary", "grouped"]:
        scores = folds.loc[method].groupby(level="seed").mean()
        for name in MODELS:
            delta = 100 * (scores[name] - scores.v7)
            rows.append(dict(method=method, model=name, accuracy=scores[name].mean(),
                             delta_pp=delta.mean(), first_pp=delta.iloc[:5].mean(),
                             repeat_pp=delta.iloc[5:].mean(), wins=(delta>1e-10).sum()))
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "v7_diagnostics_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
    meta = passengers.iloc[:N].set_index("PassengerId")[["Sex","Pclass","Age","FamilySize"]].copy()
    meta["age_band"] = pd.cut(meta.Age, [-1, 12, 18, 40, 60, 200], right=False,
                              labels=["0-11","12-17","18-39","40-59","60+"]).astype("string").fillna("missing")
    meta["family"] = pd.cut(meta.FamilySize,[0,1,4,100],labels=["alone","2-4","5+"])
    rates = (~correct).groupby([df.method, df.PassengerId]).mean().join(meta, on="PassengerId")
    rates["actual"] = df.groupby(["method","PassengerId"]).actual.first()
    rates["persistent"] = rates.v7.ge(.8)
    rates["false_positive"] = rates.v7 * (rates.actual == 0)
    rates["false_negative"] = rates.v7 * (rates.actual == 1)
    rates.to_csv(RESULTS / "v7_diagnostics_passengers.csv")
    tables = []
    for keys in [["Sex","Pclass"], ["Sex","age_band"], ["Sex","family"]]:
        for key, part in rates.reset_index().groupby(["method"]+keys, observed=True):
            method, sex, value = key
            tables.append(dict(method=method, sex=sex, dimension=keys[1], group=value,
                               n=len(part), errors_per_split=part.v7.sum(),
                               persistent=part.persistent.sum(), fp=part.false_positive.sum(),
                               fn=part.false_negative.sum(), **{k:part[k].mean() for k in MODELS}))
    groups = pd.DataFrame(tables)
    groups.to_csv(RESULTS / "v7_diagnostics_groups.csv", index=False)
    print(groups.query("method=='ordinary'").round(3).to_string(index=False))
    print(rates.groupby(level=0).persistent.sum())
    print("Persistent in both", rates.persistent.unstack(0).all(axis=1).sum())
    test = pd.read_csv(RESULTS / "v7_diagnostics_predictions.csv")
    print(test[MODELS].ne(test.v7, axis=0).sum())


if __name__ == "__main__":
    report()
