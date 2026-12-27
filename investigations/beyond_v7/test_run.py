import unittest
import numpy as np
import pandas as pd

from .run import Comparison, VARIANTS, N, predict, prefix, y


class BeyondV7Tests(unittest.TestCase):
    def test_prefix(self):
        tickets = pd.Series(["S.O./P.P. 3", "123456", "a/5. 21171"])
        self.assertEqual(prefix(tickets).tolist(), ["SOPP", "NUMERIC", "A"])

    def test_fixed_v7_and_training_only_labels(self):
        model = Comparison()
        train, valid = np.arange(700), np.arange(700, N)
        old, rule = model.predictions(train, valid, y.loc[train])
        result = predict(model, train, valid, y)
        np.testing.assert_array_equal(result.v7, old.combined)
        self.assertGreater((rule >= 0).sum(), 0)
        for name in VARIANTS:
            np.testing.assert_array_equal(result.loc[rule >= 0, name], rule[rule >= 0])
        changed = y.copy()
        changed.loc[valid] = 1 - changed.loc[valid]
        pd.testing.assert_frame_equal(result, predict(model, train, valid, changed))
