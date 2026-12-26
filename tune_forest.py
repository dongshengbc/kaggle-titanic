"""Evaluate forest tuning on unseen outer folds, then select settings on all rows."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from test_v2 import X, forest, y


if __name__ == "__main__":
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)
    search = GridSearchCV(
        forest,
        {"model__max_depth": [4, 6, 8, None], "model__min_samples_leaf": [1, 3, 5]},
        scoring="accuracy",
        cv=inner,
        n_jobs=4,
        error_score="raise",
    )
    for name, estimator in [("Original", forest), ("Tuned (nested CV)", search)]:
        scores = cross_val_score(estimator, X, y, cv=outer, scoring="accuracy", error_score="raise")
        print(f"{name}: {scores.mean():.4f} +/- {scores.std():.4f}", flush=True)

    search.fit(X, y)
    print("Selected settings on full training data:", search.best_params_)
