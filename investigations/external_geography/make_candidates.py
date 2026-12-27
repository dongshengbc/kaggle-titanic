import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from investigations.three_ideas.run import Comparison, RESULTS, passengers, N, y
from investigations.age_sensitivity.run import with_ages, predict as predict_aged
from investigations.external_geography.run import features, GEO, augmented

ages=pd.read_csv(RESULTS/'age_sensitivity_lookup.csv').set_index('PassengerId').AgeHistorical.dropna()
model=Comparison()
aged=with_ages(ages)
# Correct parsed source: external rows already joined in manifest order
geo=pd.read_csv(RESULTS/'external_geography_features.csv')[GEO]
t=np.arange(N); v=np.arange(N,len(passengers))
v7=pd.read_csv(RESULTS/'submission_v7.csv')
out={10: predict_aged(aged,t,v)}
print("v10",len(out[10]),out[10].min(),out[10].max())
base, hybrid, decision=aged.components(t,v,y)
data=aged.base.join(geo[['RoutePeers']])
pipe, data=augmented(aged.base,geo[['RoutePeers']])
pipe.fit(data.loc[t],y)
prob=pipe.predict_proba(data.loc[v])[:,1]
out[11]=np.where(decision>=0,decision,(prob+hybrid)/2>.5)
for k,pred in out.items():
 f=pd.DataFrame({'PassengerId':passengers.PassengerId.iloc[v],'Survived':pred.astype(int)})
 assert len(f)==418 and f.PassengerId.equals(v7.PassengerId) and f.Survived.isin([0,1]).all()
 f.to_csv(RESULTS/f'submission_v{k}.csv',index=False,mode='x')
 scores=[]
 for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(model.base.iloc[:N],y):
  if k==10:q=predict_aged(aged,a,b)
  else:
   bb,hh,dd=aged.components(a,b,y.iloc[a]); pp,xx=augmented(aged.base,geo[['RoutePeers']]); pp.fit(xx.loc[a],y.iloc[a]); q=np.where(dd>=0,dd,(pp.predict_proba(xx.loc[b])[:,1]+hh)/2>.5)
  scores.append((q==y.iloc[b].to_numpy()).mean())
 print(k,(pred!=v7.Survived).sum(),np.mean(scores))
