"""Build a missing-only age lookup from Pavlo Fesenko's Titanic Extended archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def match(archive, split):
    local = pd.read_csv(f"{split}.csv", usecols=["PassengerId", "Name", "Age"])
    with archive.open(f"{split}.csv") as source:
        external = pd.read_csv(source, usecols=["PassengerId", "Name", "Age_wiki"])
    matched = local.merge(external, how="outer", on=["PassengerId", "Name"],
                          validate="one_to_one", indicator=True)
    if (not matched["_merge"].eq("both").all() or not matched.PassengerId.is_unique
            or matched[["PassengerId", "Name"]].isna().any().any()):
        raise ValueError(f"Passenger identities differ for {split}")
    historical = matched.Age_wiki
    if not historical.dropna().between(0, 110).all():
        raise ValueError("Invalid historical age")
    missing = matched.Age.isna()
    differences = (matched.Age - historical).abs().dropna()
    print(split, "recovered", historical[missing].count(), "of", missing.sum(),
          "unresolved IDs", matched.loc[missing & historical.isna(), "PassengerId"].tolist())
    print("overlap", len(differences), "exact", differences.eq(0).sum(),
          "within one year", differences.le(1).sum(), "over five", differences.gt(5).sum(),
          "mean absolute difference", round(differences.mean(), 2))
    return matched.loc[missing & historical.notna(), ["PassengerId", "Age_wiki"]].rename(
        columns={"Age_wiki": "AgeHistorical"})


def build(path):
    with ZipFile(path) as archive:
        lookup = pd.concat([match(archive, split) for split in ["train", "test"]])
    if not lookup.PassengerId.is_unique:
        raise ValueError("Duplicate passenger IDs across splits")
    return lookup.sort_values("PassengerId")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    table = build(parser.parse_args().archive)
    table.to_csv("results/missing_ages_lookup.csv", index=False)
