"""Test mother and sibling survival features with strict outer/inner cross-fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from investigations.three_ideas.run import Comparison, N, RESULTS, passengers, y
from investigations.five_ideas.run import augmented
from investigations.passenger_relationships.survival_encoding import encode

VARIANTS=["v7","mother","children","siblings","parent_child","all_relatives"]


def relationship_features(graph, train, validation, labels):
    """OOF features for train rows, training-label-only features for validation."""
    inner=StratifiedKFold(5,shuffle=True,random_state=42)
    chunks=[]
    for fit,hold in inner.split(train,labels.loc[train]):
        donors=train[fit]
        frames=[]
        for relation in ("Mother","Father","Child","Sibling"):
            matrix=graph[relation]
            sub=matrix[train[hold]][:,donors]
            count=sub.getnnz(axis=1)
            total=np.asarray(sub @ labels.loc[donors].to_numpy()).ravel()
            frames.extend([pd.Series(count,index=train[hold],name=relation+"Known"),
                pd.Series(np.divide(total,count,out=np.full(len(count),.5),where=count>0),
                          index=train[hold],name=relation+"SurvivalRate")])
        chunks.append(pd.concat(frames,axis=1))
    train_features=pd.concat(chunks).sort_index()
    frames=[]
    for relation in ("Mother","Father","Child","Sibling"):
        sub=graph[relation][validation][:,train]
        count=sub.getnnz(axis=1)
        total=np.asarray(sub @ labels.loc[train].to_numpy()).ravel()
        frames.extend([pd.Series(count,index=validation,name=relation+"Known"),
            pd.Series(np.divide(total,count,out=np.full(len(count),.5),where=count>0),
                      index=validation,name=relation+"SurvivalRate")])
    return train_features,pd.concat(frames,axis=1)


def fit_variant(model, features, t,v,labels,variant):
    base,hybrid,decision=model.components(t,v,labels)
    extra=features.loc[:,[]]
    if variant in ("mother","parent_child","all_relatives"):
        extra=extra.join(features[["MotherKnown","MotherSurvivalRate"]])
    if variant in ("children","parent_child","all_relatives"):
        extra=extra.join(features[["ChildKnown","ChildSurvivalRate"]])
    if variant in ("siblings","all_relatives"):
        extra=extra.join(features[["SiblingKnown","SiblingSurvivalRate"]])
    if variant=="all_relatives":
        extra=extra.join(features[["FatherKnown","FatherSurvivalRate"]])
    logistic,data=augmented(model.base,extra)
    logistic.fit(data.loc[t],labels.loc[t])
    prob=logistic.predict_proba(data.loc[v])[:,1]
    result=np.where(decision>=0,decision,(prob+hybrid)/2>.5)
    return result


def fold(model,method,seed,number,t,v):
    tr,va=relationship_features(model.links,t,v,y)
    if method=="grouped" and ((va.filter(regex="Known$").to_numpy()>0).any()
                               or (va.filter(regex="Known$").to_numpy()>0).any()):
        raise ValueError("Grouped fold has relationship outcomes")
    out={"method":method,"seed":seed,"fold":number}
    for name in VARIANTS:
        pred=fit_variant(model,pd.concat([tr,va]).sort_index(),t,v,y.loc[t],name)
        out[name+"_accuracy"]=(pred==y.loc[v].to_numpy()).mean()
    out["mother_known"]=(va.MotherKnown>0).sum()
    out["child_known"]=(va.ChildKnown>0).sum()
    out["sibling_known"]=(va.SiblingKnown>0).sum()
    return out


def run(seeds=range(117,127)):
    model=Comparison(); jobs=[]
    for method,cls in [("ordinary",StratifiedKFold),("grouped",StratifiedGroupKFold)]:
        groups=model.groups[:N] if method=="grouped" else None
        for seed in seeds:
            cv=cls(5,shuffle=True,random_state=seed)
            for number,(t,v) in enumerate(cv.split(model.base.iloc[:N],y,groups),1):
                jobs.append(delayed(fold)(model,method,seed,number,t,v))
    folds=pd.DataFrame(Parallel(n_jobs=1)(jobs))
    folds.to_csv(RESULTS/"family_survival_feature_folds.csv",index=False)
    print(folds.groupby("method")[[x+"_accuracy" for x in VARIANTS]].mean())
    return folds


if __name__=="__main__":run()
