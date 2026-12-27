import unittest
import numpy as np
import pandas as pd
from .run import Experiment, categories, passengers, y, N


class FeatureTests(unittest.TestCase):
    def test_counts_exclude_self(self):
        p = passengers.iloc[:3].copy()
        p["Ticket"] = "same"
        p["Sex"] = ["female", "male", "male"]
        p["Age"] = [35, 38, 5]
        party = categories(p)["party"]
        self.assertEqual(party.Women.tolist(), ["female-0", "male-1", "male-1"])
        self.assertEqual(party.Children.tolist(), ["female-1", "male-1", "male-0"])

    def test_fixed_reference_and_isolation(self):
        model = Experiment()
        t, v = np.arange(700), np.arange(700, N)
        old, rule = model.predictions(t, v, y.loc[t])
        result = model.compare(t, v, y, combinations=True)
        np.testing.assert_array_equal(old.combined, result.v7)
        changed = y.copy()
        changed.loc[v] = 1 - changed.loc[v]
        pd.testing.assert_frame_equal(result, model.compare(t, v, changed, combinations=True))
        for name in result.columns.difference(["PassengerId", "consensus", "known_family"]):
            np.testing.assert_array_equal(result.loc[rule >= 0, name], rule[rule >= 0])
        no_family = ~result.known_family
        np.testing.assert_array_equal(result.loc[no_family, "family_weight"], result.loc[no_family, "v7"])
