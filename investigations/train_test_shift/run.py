"""Compare Titanic train/test feature distributions and save auditable summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

from test_v2 import passengers, y, train_df, test_df

OUT=Path("results")
N=len(train_df)
tr,te=passengers.iloc[:N].copy(),passengers.iloc[N:].copy()


def category(series):
    return series.astype("string").fillna("<MISSING>")


def summary():
    rows=[]
    numeric=["Age","Fare","FarePerPerson","SibSp","Parch","FamilySize"]
    categorical=["Sex","Pclass","Title","FamilyGroup","Embarked","HasCabin"]
    for col in numeric:
        a,b=tr[col],te[col]
        rows.append(dict(feature=col,kind="numeric",train_missing=a.isna().mean(),test_missing=b.isna().mean(),
            train_mean=a.mean(),test_mean=b.mean(),train_median=a.median(),test_median=b.median(),
            train_sd=a.std(),test_sd=b.std(),train_unique=a.nunique(),test_unique=b.nunique()))
    for col in categorical:
        a,b=category(tr[col]),category(te[col])
        levels=sorted(set(a)|set(b))
        for level in levels:
            rows.append(dict(feature=col,kind="category",level=level,
                train_share=(a==level).mean(),test_share=(b==level).mean(),
                delta_pp=100*((b==level).mean()-(a==level).mean())))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"train_test_distribution.csv",index=False)
    print(out[out.kind=="numeric"].round(3).to_string(index=False))
    print(out[out.kind=="category"].sort_values(["feature","delta_pp"]).groupby("feature").apply(
        lambda x: pd.concat([x.head(3),x.tail(3)])).round(3).to_string(index=False))

if __name__=="__main__":summary()
