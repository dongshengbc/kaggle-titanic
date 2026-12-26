"""Compare default Gradient Boosting with grid search on matched outer folds."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from test_v2 import X, boosting, y


if __name__ == "__main__":
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)
    search = GridSearchCV(
        boosting,
        {
            "model__learning_rate": [0.05, 0.1],
            "model__n_estimators": [100, 200],
            "model__max_depth": [2, 3, 4],
            "model__min_samples_leaf": [1, 5],
        },
        scoring="accuracy",
        cv=inner,
        n_jobs=4,
        error_score="raise",
    )
    for name, estimator in [("Default", boosting), ("Tuned (nested CV)", search)]:
        scores = cross_val_score(
            estimator, X, y, cv=outer, scoring="accuracy", error_score="raise"
        )
        print(f"{name}: {scores.mean():.2%} +/- {scores.std():.2%}")
        print("Fold accuracies:", scores.round(4), flush=True)

    search.fit(X, y)
    print("Selected settings on full training data:", search.best_params_)
