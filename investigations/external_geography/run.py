"""Evaluate pre-voyage geography without using external outcomes."""
import argparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from investigations.age_sensitivity.run import with_ages
from investigations.three_ideas.run import Comparison, RESULTS, passengers, N, y
from investigations.five_ideas.run import augmented

GEO = ["HomeRegion", "DestinationRegion", "SameCity", "RoutePeers"]


def extract(path):
    tables = []
    with ZipFile(path) as archive:
        for split in ("train", "test"):
            with archive.open(split + ".csv") as source:
                geo = pd.read_csv(source, usecols=["PassengerId", "Name", "Hometown", "Destination"])
            local = pd.read_csv(split + ".csv", usecols=["PassengerId", "Name"])
            joined = local.merge(geo, on=["PassengerId", "Name"], how="outer",
                                 validate="one_to_one", indicator=True)
            if not joined._merge.eq("both").all():
                raise ValueError("Passenger identity mismatch")
            tables.append(joined)
    data = pd.concat(tables).set_index("PassengerId").loc[passengers.PassengerId]
    return data[["Hometown", "Destination"]].reset_index(drop=True)


def normalize(series):
    return (series.fillna("").str.replace(r"\[[^\]]*\]", "", regex=True)
            .str.strip(" ,").str.replace(r",\s*", ", ", regex=True)
            .replace({"New York City": "New York, New York, US",
                      "Stoughton, Massachusetts": "Stoughton, Massachusetts, US",
                      "Milwaukee, Wisconsin": "Milwaukee, Wisconsin, US",
                      "Washington, DC US": "Washington, DC, US",
                      "Stamford, Connecticut US": "Stamford, Connecticut, US"}))


def features(raw):
    home = normalize(raw.Hometown).str.removesuffix(", UK")
    dest = normalize(raw.Destination)
    country = home.str.split(", ").str[-1].replace({
        "England": "Britain", "Scotland": "Britain", "Wales": "Britain",
        "North Somerset England": "Britain", "Northern Ireland": "Ireland",
        "": "Unknown"})
    region = dest.str.split(", ").str[-1].replace("", "Unknown")
    ny = dest.str.endswith(", New York, US")
    region = region.mask(ny, "New York State")
    source_city = home.str.split(", ").str[0]
    destination_city = dest.str.split(", ").str[0]
    valid = ~source_city.isin(["", "Unknown"]) & ~destination_city.isin(["", "Unknown"])
    same = (source_city.eq(destination_city) & country.eq(dest.str.split(", ").str[-1]))
    routes = pd.DataFrame(dict(home=source_city, country=country, destination=dest,
                               ticket=passengers.Ticket))
    size = routes.groupby(["home", "country", "destination"]).ticket.transform("nunique")
    return pd.DataFrame(dict(HomeRegion=country, DestinationRegion=region,
        SameCity=np.where(valid, np.where(same, "same", "different"), "unknown"),
        RoutePeers=np.where(valid, np.where(size > 1, "shared", "solo ticket"), "unknown")))


def predict(model, aged, geography, t, v, labels):
    base, hybrid, rule = model.components(t, v, labels)
    age_base, age_hybrid, _ = aged.components(t, v, labels)
    scores = {"v7": (base + hybrid)/2, "ages": (age_base + age_hybrid)/2}
    geo = geography.copy()
    for col in GEO[:2]:
        counts = geo.loc[t, col].value_counts()
        geo[col] = geo[col].where(geo[col].isin(counts[counts >= 10].index), "Other")
    for name, columns in [(col, [col]) for col in GEO] + [("all_geo", GEO)]:
        pipeline, data = augmented(model.base, geo[columns])
        pipeline.fit(data.loc[t], labels.loc[t])
        scores[name] = (pipeline.predict_proba(data.loc[v])[:, 1] + hybrid)/2
        if name in ("DestinationRegion", "RoutePeers", "all_geo"):
            pipeline, data = augmented(aged.base, geo[columns])
            pipeline.fit(data.loc[t], labels.loc[t])
            scores["ages_" + name] = (pipeline.predict_proba(data.loc[v])[:, 1] + age_hybrid)/2
    result = pd.DataFrame(scores, index=v).gt(.5).astype(int)
    result.loc[rule >= 0, :] = rule[rule >= 0, None]
    return result


def fold(model, aged, geo, method, seed, number, t, v):
    p = predict(model, aged, geo, t, v, y.loc[t])
    return dict(method=method, seed=seed, fold=number, **p.eq(y.loc[v], axis=0).mean().to_dict())


def run(geo):
    ages = pd.read_csv(RESULTS / "age_sensitivity_lookup.csv").set_index("PassengerId").AgeHistorical.dropna()
    model, aged = Comparison(), with_ages(ages)
    test = predict(model, aged, geo, np.arange(N), np.arange(N, len(passengers)), y)
    ref = pd.read_csv(RESULTS / "submission_v7.csv")
    np.testing.assert_array_equal(test.v7, ref.Survived)
    np.testing.assert_array_equal(passengers.PassengerId.loc[test.index], ref.PassengerId)
    test.rename_axis("row").assign(PassengerId=ref.PassengerId.to_numpy()).to_csv(
        RESULTS / "external_geography_predictions.csv", index=False)
    jobs = []
    for method, cls in [("ordinary", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
        groups = model.groups[:N] if method == "grouped" else None
        for seed in range(107,117):
            cv = cls(5, shuffle=True, random_state=seed)
            for i, (t, v) in enumerate(cv.split(model.base.iloc[:N], y, groups), 1):
                if groups is not None and np.intersect1d(groups[t], groups[v]).size:
                    raise ValueError("Group overlap")
                jobs.append(delayed(fold)(model, aged, geo, method, seed, i, t, v))
    folds = pd.DataFrame(Parallel(n_jobs=4)(jobs))
    folds.to_csv(RESULTS / "external_geography_folds.csv", index=False)
    rows = []
    for method, group in folds.groupby("method"):
        avg = group.groupby("seed")[test.columns].mean()
        for name in test:
            diff = 100*(avg[name]-avg.v7)
            rows.append(dict(method=method, variant=name, accuracy=avg[name].mean(),
                             delta_pp=diff.mean(), first_pp=diff.iloc[:5].mean(),
                             repeat_pp=diff.iloc[5:].mean(), wins=(diff > 1e-9).sum(),
                             losses=(diff < -1e-9).sum(), changes=(test[name]!=test.v7).sum()))
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "external_geography_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive")
    args = parser.parse_args()
    path = RESULTS / "external_geography_features.csv"
    if args.archive:
        features(extract(args.archive)).assign(PassengerId=passengers.PassengerId).to_csv(path, index=False)
    data = pd.read_csv(path)
    np.testing.assert_array_equal(data.PassengerId, passengers.PassengerId)
    run(data[GEO])
