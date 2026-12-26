"""Compare Titanic features using the same validation passengers for each model."""
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from test_v2 import X, y, pipe, train_fe, cat_cols, cross_val_score

title = train_fe["Name"].str.extract(r",\s*([^.]+)\.", expand=False)
title = title.replace({"Mme": "Mrs", "Mlle": "Miss", "Ms": "Miss"})
title = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
sex_class = train_fe["Sex"] + "_" + train_fe["Pclass"].astype(str)

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
folds = list(cv.split(X, y))
print("Repeated 5-fold accuracy, change vs v2, repeats improved")
for name, extra in [
    ("v2", {}),
    ("+ title", {"Title": title}),
    ("+ sex by class", {"SexClass": sex_class}),
    ("+ both", {"Title": title, "SexClass": sex_class}),
]:
    model = clone(pipe)
    transformers = model["prep"].transformers
    key, encoder, _ = transformers[1]
    transformers[1] = (key, encoder, cat_cols + list(extra))
    scores = cross_val_score(model, X.assign(**extra), y, cv=folds, scoring="accuracy")
    repeats = scores.reshape(5, 5).mean(axis=1)
    if not extra:
        baseline = repeats
    diff = repeats - baseline
    print(f"{name:16} {repeats.mean():.2%}  {diff.mean()*100:+.2f} pp  {(diff > 0).sum()}/5")
