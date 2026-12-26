"""Generate a versioned Titanic submission and log its five-fold validation scores."""
import argparse
import csv
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from test_v2 import X, boosting, feature_cols, forest, pipe, test_fe, y

RESULTS = Path("results")
MODELS = {"boosting": boosting, "logistic": pipe, "forest": forest}


def evaluate(model):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", error_score="raise")
    return {
        "model": str(model["model"]),
        "features": " ".join(feature_cols),
        "cv_mean": f"{scores.mean():.5f}",
        "cv_std": f"{scores.std():.5f}",
    }


def log_result(output, metrics, kaggle_ref="", public_score=""):
    log = RESULTS / "experiments.csv"
    row = {"file": output.name, **metrics, "kaggle_ref": kaggle_ref, "public_score": public_score}
    with log.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def predict(model):
    model.fit(X, y)
    submission = test_fe[["PassengerId"]].copy()
    submission["Survived"] = model.predict(test_fe[feature_cols])
    sample = pd.read_csv("gender_submission.csv")
    if not submission.columns.equals(sample.columns) or not submission["PassengerId"].equals(
        sample["PassengerId"]
    ):
        raise ValueError("Columns or passenger IDs differ from the Kaggle sample")
    if not submission["Survived"].isin([0, 1]).all():
        raise ValueError("Expected a binary prediction for every passenger")
    return submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="boosting")
    model = MODELS[parser.parse_args().model]
    metrics = evaluate(model)
    submission = predict(model)
    RESULTS.mkdir(exist_ok=True)
    versions = [
        int(path.stem.removeprefix("submission_v"))
        for path in RESULTS.glob("submission_v*.csv")
        if path.stem.removeprefix("submission_v").isdigit()
    ]
    output = RESULTS / f"submission_v{max(versions, default=0) + 1}.csv"
    submission.to_csv(output, index=False, mode="x")
    log_result(output, metrics)
    print(f"Wrote {len(submission)} predictions to {output}. CV accuracy {metrics['cv_mean']}")
