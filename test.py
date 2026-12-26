import numpy as np 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.model_selection import train_test_split

import pandas as pd 

drop_cols = ["Survived", "PassengerId", "Name", "Ticket", "Cabin"]


train_df = pd.read_csv("train.csv")

# Feature engineering
train_fe=train_df.copy()

sex_map = {"female":0, "male": 1}
train_fe["Sex_num"] = train_fe["Sex"].map(sex_map)

mean_age = train_df["Age"].mean()
train_fe["Age_num"] = train_fe["Age"].fillna(mean_age)

train_fe["FamilySize"] = train_fe["SibSp"] + train_fe["Parch"] + 1
train_fe["IsAlone"] = (train_fe["FamilySize"] == 1).astype(int)

feature_cols = [
    "Pclass",
    "Sex_num",
    "Age_num",
    "Fare",
    "FamilySize",
    "IsAlone",
]

print(f"Features: {feature_cols}")

X = train_fe[feature_cols]
y = train_fe["Survived"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")


pipe = make_pipeline(
    LogisticRegression()
)

pipe.fit(X_train, y_train)
accu_score = accuracy_score(y_test, pipe.predict(X_test))

print(f"Accuracy score: {accu_score}")






# Custom scoreer that thresholds continuous prediction at 0.5