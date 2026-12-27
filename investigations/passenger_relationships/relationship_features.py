"""Unlabeled roles and interactions."""
import numpy as np
import pandas as pd


def features(p, graph):
    roles = pd.DataFrame(index=p.index)
    roles["IsChild"] = (p.Age < 18) | (p.Age.isna() & (p.Title == "Master"))
    roles["NumChildren"] = graph["Child"].getnnz(axis=1)
    roles["NumSiblings"] = graph["Sibling"].getnnz(axis=1)
    for role, sex in [("Mother", "female"), ("Father", "male")]:
        roles["Is" + role] = (roles.NumChildren > 0) & (p.Sex == sex)
        roles["Has" + role] = graph[role].getnnz(axis=1) > 0
    roles["IsHusband"] = graph["Wife"].getnnz(axis=1) > 0
    roles["IsWife"] = graph["Husband"].getnnz(axis=1) > 0
    interactions = pd.DataFrame(index=p.index)
    for role in ("Child", "Mother", "Father", "Husband", "Wife"):
        interactions[role + "Class"] = np.where(roles["Is" + role], p.Pclass.astype(str), "other")
    interactions["ChildWithMother"] = roles.IsChild & roles.HasMother
    interactions["ChildWithBothParents"] = roles.HasMother & roles.HasFather
    interactions["MotherWithMultipleChildren"] = roles.IsMother & (roles.NumChildren > 1)
    return roles.astype(int), interactions.astype(str)
