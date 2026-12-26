import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train_df = pd.read_csv("train.csv")

train_fe = train_df.copy()
train_fe["Title"] = train_fe["Name"].str.extract(
    r",\s*([^.]+)\.", expand=False
)
train_fe["Sex_num"] = train_fe["Sex"].map({"female": 0, "male": 1})
train_fe["FamilySize"] = train_fe["SibSp"] + train_fe["Parch"] + 1
train_fe["FamilyGroup"] = pd.cut(
    train_fe["FamilySize"],
    bins=[0, 1, 4, float("inf")],
    labels=["Alone", "Small", "Large"],
)

train_fe["HasCabin"] = train_fe["Cabin"].notna().astype(int)

# Count ticket holders across the full passenger list, including unlabeled rows.
test_tickets = pd.read_csv("test.csv", usecols=["Ticket"])["Ticket"]
ticket_counts = pd.concat([train_fe["Ticket"], test_tickets]).value_counts()
train_fe["FarePerPerson"] = train_fe["Fare"] / train_fe["Ticket"].map(ticket_counts)

num_cols = ["Sex_num", "Age", "Fare", "HasCabin", "FarePerPerson"]
cat_cols = ["Pclass", "Title", "FamilyGroup"]
feature_cols = num_cols + cat_cols

X = train_fe[feature_cols]
y = train_fe["Survived"].astype(int)

preprocess = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]),
        num_cols,
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]),
        cat_cols,
    ),
])

pipe = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000)),
])

# 1) Single-split check (stratified so class ratio matches)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(f"Holdout accuracy: {accuracy_score(y_test, y_pred):.4f}")

# 2) More reliable CV estimate (imputer + scaler + OHE fit inside each fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
print(f"5-fold CV accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
