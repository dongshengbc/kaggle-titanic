"""Shared feature definitions for validation and submission generation."""
import numpy as np
from sklearn.base import clone

from test_v2 import cat_cols, num_cols, passengers, pipe as logistic_regression, y

NUMERIC = ("TicketGroupSize", "FamilySize", "IsAlone", "AgeClass")
CATEGORICAL = ("Deck", "Embarked", "SexClass")
FEATURES = NUMERIC + CATEGORICAL


def engineered_features():
    frame = passengers.copy()
    frame["TicketGroupSize"] = frame.groupby("Ticket")["PassengerId"].transform("size")
    frame["IsAlone"] = frame.FamilySize.eq(1).astype(int)
    frame["Deck"] = frame.Cabin.str[0].fillna("Unknown")
    frame["Embarked"] = frame.Embarked.astype(object).where(frame.Embarked.notna(), np.nan)
    frame["AgeClass"] = frame.Age * frame.Pclass
    frame["SexClass"] = frame.Sex + "_" + frame.Pclass.astype(str)

    return frame[list(FEATURES)]


def build(extras):
    """Replace FamilyGroup when testing exact size or its solo indicator."""
    frame = passengers.assign(**engineered_features())
    numeric = num_cols + [f for f in NUMERIC if f in extras]
    categorical = cat_cols + [f for f in CATEGORICAL if f in extras]
    if "FamilySize" in extras or "IsAlone" in extras:
        categorical.remove("FamilyGroup")
    model = clone(logistic_regression)
    model["prep"].transformers = [
        (name, transformer, {"num": numeric, "cat": categorical}[name])
        for name, transformer, _ in model["prep"].transformers
    ]
    data = frame[numeric + categorical]
    return model, data.iloc[:len(y)], data.iloc[len(y):].reset_index(drop=True)
