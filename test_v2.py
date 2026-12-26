import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train_df = pd.read_csv("train.csv")

test_df = pd.read_csv("test.csv")
passengers = pd.concat([train_df.drop(columns="Survived"), test_df], ignore_index=True)
passengers["Title"] = passengers["Name"].str.extract(
    r",\s*([^.]+)\.", expand=False
)
passengers["Sex_num"] = passengers["Sex"].map({"female": 0, "male": 1})
passengers["FamilySize"] = passengers["SibSp"] + passengers["Parch"] + 1
passengers["FamilyGroup"] = pd.cut(
    passengers["FamilySize"],
    bins=[0, 1, 4, float("inf")],
    labels=["Alone", "Small", "Large"],
)

passengers["HasCabin"] = passengers["Cabin"].notna().astype(int)

# Count ticket holders across the full passenger list, including unlabeled rows.
ticket_counts = passengers["Ticket"].value_counts()
passengers["FarePerPerson"] = passengers["Fare"] / passengers["Ticket"].map(ticket_counts)

train_fe = passengers.iloc[:len(train_df)]
test_fe = passengers.iloc[len(train_df):].reset_index(drop=True)

num_cols = ["Sex_num", "Age", "Fare", "HasCabin", "FarePerPerson"]
cat_cols = ["Pclass", "Title", "FamilyGroup"]
feature_cols = num_cols + cat_cols

X = train_fe[feature_cols]
y = train_df["Survived"].astype(int)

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

forest = clone(pipe).set_params(
    model=RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42
    )
)


boosting = clone(pipe).set_params(model=GradientBoostingClassifier(random_state=42))


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=0
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in [
        ("Logistic Regression", pipe),
        ("Random Forest", forest),
        ("Gradient Boosting", boosting),
    ]:
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        print(name)
        print(f"Holdout accuracy: {accuracy:.4f}")
        print(f"5-fold CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")
