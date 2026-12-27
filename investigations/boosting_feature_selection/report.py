"""Check paired scores and summarize ticket coverage without refitting."""
import numpy as np
import pandas as pd
from .run import RESULTS, VARIANTS, select

KEY = ["method", "seed", "fold"]


def summarize(frame, phase):
    scores = frame.pivot(index=KEY, columns="variant", values="accuracy")
    if len(scores) != 50 or scores.isna().any().any():
        raise ValueError("Expected 50 matched folds per configuration")
    if phase == "screen":
        previous = pd.read_csv(RESULTS / "boosting_all_features_folds.csv").set_index(KEY)
        for key, prior in [("baseline", "regularized"), ("all", "boosting_all")]:
            np.testing.assert_allclose(scores[key], previous.loc[scores.index, prior])
    if frame.loc[frame.method == "grouped", "connected"].sum():
        raise ValueError("Unexpected ticket link in grouped validation")
    rows = []
    for (method, name), data in frame.groupby(["method", "variant"]):
        if name != "v6":
            expected = 8 if name == "baseline" else 32 + 2 * len(VARIANTS[name])
            if not data.inputs.eq(expected).all():
                raise ValueError("Wrong column count")
        if not data.groupby("seed").n.sum().eq(891).all():
            raise ValueError("Incorrect validation size")
        diff = scores.loc[method, name] - scores.loc[method, "baseline"]
        connected = data.connected.sum()
        rows.append(dict(phase=phase, method=method, variant=name, accuracy=data.accuracy.mean(),
                         delta_vs_baseline_pp=100 * diff.mean(),
                         seeds_better=(diff.groupby(level="seed").mean() > 0).sum(),
                         linked_accuracy=data.connected_correct.sum() / connected if connected else np.nan,
                         unlinked_accuracy=data.isolated_correct.sum() / (data.n.sum() - connected)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    screen = pd.read_csv(RESULTS / "boosting_selection_screen.csv")
    check = pd.read_csv(RESULTS / "boosting_selection_check.csv")
    assert set(screen.seed).isdisjoint(check.seed)
    assert select(screen) in set(check.variant)
    summary = pd.concat([summarize(screen, "screen"), summarize(check, "check")])
    summary.to_csv(RESULTS / "boosting_selection_summary.csv", index=False)
    print(summary[summary.variant.isin(["Ticket", "baseline", "all", "no_survival", "v6"])].round(5))
