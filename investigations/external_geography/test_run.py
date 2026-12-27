import unittest
import numpy as np
import pandas as pd
from .run import Comparison, GEO, RESULTS, N, normalize, passengers, predict, with_ages, y


class GeographyTests(unittest.TestCase):
    def test_normalization(self):
        result = normalize(pd.Series(["New York City", "Dublin, Ireland[note 1]", None]))
        self.assertEqual(result.tolist(), ["New York, New York, US", "Dublin, Ireland", ""])

    def test_training_only_and_reference(self):
        model = Comparison()
        geo = pd.read_csv(RESULTS / "external_geography_features.csv")
        np.testing.assert_array_equal(geo.PassengerId, passengers.PassengerId)
        self.assertFalse(geo[GEO].isna().any().any())
        ages = pd.read_csv(RESULTS / "age_sensitivity_lookup.csv").set_index("PassengerId").AgeHistorical.dropna()
        aged = with_ages(ages)
        self.assertEqual(aged.base.Age.isna().sum(), 2)
        t, v = np.arange(700), np.arange(700, N)
        result = predict(model, aged, geo[GEO], t, v, y.loc[t])
        reversed_labels = y.copy()
        reversed_labels.loc[v] = 1 - reversed_labels.loc[v]
        pd.testing.assert_frame_equal(result, predict(model, aged, geo[GEO], t, v, reversed_labels))
        ref, decision = model.predictions(t, v, y.loc[t])
        np.testing.assert_array_equal(result.v7, ref.combined)
        for col in result:
            np.testing.assert_array_equal(result.loc[decision >= 0, col], decision[decision >= 0])
