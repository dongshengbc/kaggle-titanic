import unittest
import numpy as np
import pandas as pd
from .run import Comparison, MODELS, N, predict, y


class ModelTests(unittest.TestCase):
    def test_label_isolation_and_v7(self):
        model = Comparison()
        t, v = np.arange(700), np.arange(700, N)
        original = predict(model, t, v, y)
        changed = y.copy()
        changed.iloc[v] = 1 - changed.iloc[v]
        pd.testing.assert_frame_equal(original, predict(model, t, v, changed))
        reference, decision = model.predictions(t, v, y.loc[t])
        np.testing.assert_array_equal(original.v7, reference.combined)
        for name in MODELS:
            np.testing.assert_array_equal(original.loc[decision >= 0, name], decision[decision >= 0])

    def test_single_sex_targets(self):
        model = Comparison()
        t = np.arange(700)
        for sex in (0, 1):
            v = np.flatnonzero(model.base.Sex_num.to_numpy() == sex)
            v = v[(v >= 700) & (v < N)]
            self.assertTrue(predict(model, t, v, y.loc[t])[MODELS].isin([0, 1]).all().all())
