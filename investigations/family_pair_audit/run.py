"""Export inferred parent-child and sibling pairs with the evidence used."""
from pathlib import Path
import pandas as pd
from investigations.passenger_relationships.identify_relationships import graph
from test_v2 import passengers

OUT=Path("results")
g=graph(passengers)


def export():
    p=passengers.copy().set_index("PassengerId")
    p["PassengerId"]=p.index
    pairs=[]
    for role in ("Mother","Father","Sibling"):
        a,b=g[role].nonzero()
        for i,j in zip(a,b):
            if i>j: continue
            left,right=p.iloc[i],p.iloc[j]
            pairs.append(dict(relation=role,PassengerId=int(left.PassengerId),
                Name=left.Name,Age=left.Age,Sex=left.Sex,Pclass=left.Pclass,
                Ticket=left.Ticket,SibSp=left.SibSp,Parch=left.Parch,
                RelatedPassengerId=int(right.PassengerId),RelatedName=right.Name,
                RelatedAge=right.Age,RelatedSex=right.Sex,RelatedPclass=right.Pclass,
                RelatedTicket=right.Ticket,RelatedSibSp=right.SibSp,RelatedParch=right.Parch,
                shared_ticket=left.Ticket==right.Ticket,
                shared_surname=left.Name.split(',')[0].strip().casefold()==right.Name.split(',')[0].strip().casefold(),
                reported_family_size=left.FamilySize==right.FamilySize,
                both_labeled=left.PassengerId<=891 and right.PassengerId<=891))
    out=pd.DataFrame(pairs)
    out.to_csv(OUT/"family_pairs_inferred.csv",index=False)
    print(out.groupby("relation").agg(pairs=("PassengerId","size"),
        labeled=("both_labeled","sum"),test_pairs=("both_labeled",lambda s:(~s).sum()),
        exact_age=("Age",lambda x:x.notna().sum())).to_string())
    print(out.groupby("relation")[["shared_ticket","shared_surname"]].sum())
    return out

if __name__=="__main__":export()
