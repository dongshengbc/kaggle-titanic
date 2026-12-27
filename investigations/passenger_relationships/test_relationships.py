import unittest

import numpy as np
import pandas as pd

from investigations.feature_engineering.run import splits
from test_v2 import passengers, y
from .identify_relationships import graph, N
from .survival_encoding import cross_fit, encode


class RelationshipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links = graph(passengers)

    def test_graph(self):
        for kind, matrix in self.links.items():
            self.assertFalse(matrix.diagonal().any())
            self.assertEqual(matrix.multiply(self.links["Ticket"]).nnz, matrix.nnz)
        for kind in ("Mother", "Father", "Husband", "Wife"):
            self.assertLessEqual(self.links[kind].getnnz(axis=1).max(), 1)
        self.assertEqual((self.links["Mother"] + self.links["Father"]
                          != self.links["Child"].T).nnz, 0)
        self.assertEqual((self.links["Wife"] != self.links["Husband"].T).nnz, 0)

    def test_label_isolation(self):
        t, v = next(splits())[2][0]
        original = cross_fit(self.links, t, v, y)
        changed = y.copy()
        changed.iloc[v] = 1 - changed.iloc[v]
        pd.testing.assert_frame_equal(original, cross_fit(self.links, t, v, changed))
        i = original.loc[t, "FamilyKnown"].idxmax()
        changed.iloc[i] = 1 - changed.iloc[i]
        after = cross_fit(self.links, t, v, changed)
        pd.testing.assert_series_equal(original.loc[i], after.loc[i])
        self.assertFalse(after.equals(original))
        with self.assertRaises(ValueError):
            encode(self.links, t, t, y)

    def test_coverage_and_unknown(self):
        test = np.arange(N, len(passengers))
        encoded = encode(self.links, test, np.arange(N), y)
        self.assertEqual((encoded.FamilyKnown > 0).sum(), 115)
        self.assertEqual((encoded.TicketKnown > 0).sum(), 152)
        for kind in self.links:
            self.assertTrue(encoded.loc[encoded[kind+"Known"] == 0, kind+"Rate"].eq(.5).all())

    def test_group_separation(self):
        for method, _, parts in splits():
            if method == "grouped":
                for t, v in parts:
                    self.assertEqual(self.links["Ticket"][v][:, t].nnz, 0)
