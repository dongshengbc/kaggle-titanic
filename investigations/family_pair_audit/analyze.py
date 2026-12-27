"""Analyze survival concordance for inferred parent-child and sibling pairs."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from investigations.feature_engineering.run import splits
from investigations.passenger_relationships.identify_relationships import graph
from test_v2 import passengers,y

N=len(y)


def run():
    edges=graph(passengers)
    controls=pd.get_dummies(passengers.iloc[:N][["Sex","Pclass"]].astype(str),dtype=float)
    controls["Age"]=passengers.Age.iloc[:N].fillna(0).to_numpy()
    controls["AgeMissing"]=passengers.Age.iloc[:N].isna().to_numpy()
    cv=next(f for method,seed,f in splits() if method=="grouped" and seed==42)
    prob=cross_val_predict(LogisticRegression(max_iter=1000),controls,y,cv=cv,method="predict_proba")[:,1]
    residual=y.to_numpy()-prob
    rows=[]
    for relation in ["Mother","Father","Sibling"]:
        a,b=edges[relation].nonzero()
        seen=set()
        for i,j in zip(a,b):
            if i>=N or j>=N or i==j:continue
            key=tuple(sorted((i,j)))
            if relation=="Sibling" and key in seen:continue
            seen.add(key)
            rows.append(dict(relation=relation,a=i,b=j,ida=i+1,idb=j+1,
                             sexa=passengers.Sex.iloc[i],sexb=passengers.Sex.iloc[j],
                             classa=passengers.Pclass.iloc[i],classb=passengers.Pclass.iloc[j],
                             agea=passengers.Age.iloc[i],ageb=passengers.Age.iloc[j],
                             ya=int(y.iloc[i]),yb=int(y.iloc[j]),
                             concordant=int(y.iloc[i]==y.iloc[j]),
                             resida=residual[i],residb=residual[j]))
    pairs=pd.DataFrame(rows)
    pairs.to_csv("results/family_pair_survival.csv",index=False)
    output=[]
    for relation,g in pairs.groupby("relation"):
        both=(g.ya==1)&(g.yb==1)
        neither=(g.ya==0)&(g.yb==0)
        a_surv=g.ya.mean();b_surv=g.yb.mean()
        output.append(dict(relation=relation,pairs=len(g),both_survived=both.sum(),
                           one_survived=(g.ya!=g.yb).sum(),neither_survived=neither.sum(),
                           concordant=g.concordant.mean(),
                           residual_correlation=g.resida.corr(g.residb)))
    summary=pd.DataFrame(output)
    summary.to_csv("results/family_pair_survival_summary.csv",index=False)
    print(summary.to_string(index=False))
    print(pairs.groupby(["relation","classa"])[["concordant","ya","yb"]].mean())
    for relation,g in pairs.groupby("relation"):
        print(relation,pd.crosstab(g.ya,g.yb))
if __name__=="__main__":run()
