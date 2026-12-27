import unittest
import numpy as np
import pandas as pd
from .run import Comparison, consensus, impute_age, y


class ComparisonTests(unittest.TestCase):
    def test_conflict_and_ineligible(self):
        groups = np.array([0, 0, 0, 0, 4])
        eligible = np.array([True, True, True, False, True])
        train, targets = np.arange(2), np.arange(2, 5)
        for labels, expected in [([0, 1], -1), ([1, 1], 1), ([0, 0], 0)]:
            actual = consensus(groups, eligible, train, targets, pd.Series(labels))
            np.testing.assert_array_equal(actual, [expected, -1, -1])
        with self.assertRaises(ValueError):
            consensus(groups, eligible, train, train, pd.Series([0, 1]))

    def test_train_only_medians(self):
        frame = pd.DataFrame(dict(Title=["Mr", "Mr", "Mrs", "Mr", "Mr", "Mr", "Dr"],
                                  Pclass=[1, 1, 2, 1, 1, 3, 1],
                                  Age=[10, 30, 40, 80, np.nan, np.nan, np.nan]))
        result = impute_age(frame, np.arange(3))
        np.testing.assert_array_equal(result.Age, [10, 30, 40, 80, 20, 20, 30])

    def test_validation_outcomes_have_no_effect(self):
        model = Comparison()
        train, targets = np.arange(700), np.arange(700, len(y))
        changed = y.copy()
        changed.loc[targets] = 1 - changed.loc[targets]
        a, da = model.predictions(train, targets, y)
        b, db = model.predictions(train, targets, changed)
        pd.testing.assert_frame_equal(a, b)
        np.testing.assert_array_equal(da, db)
