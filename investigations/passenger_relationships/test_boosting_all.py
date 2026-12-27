import unittest

import numpy as np

from test_v2 import passengers, y
from .boosting_all import AllFeatures, full_fit, N


class BoostingAuditTests(unittest.TestCase):
    def test_model_inputs_and_tree_splits(self):
        candidate, report = full_fit(AllFeatures())
        self.assertEqual(report.groupby("group").size().to_dict(), {
            "baseline": 8, "engineered": 7, "roles": 9, "interactions": 8, "survival": 16})
        self.assertTrue(report.index.is_unique)
        self.assertTrue((report["columns"] > 0).all())
        self.assertNotIn("Survived", report.index)
        self.assertTrue({"HusbandKnown", "HusbandRate", "FamilyGroup", "FamilySize"} <= set(report.index))
        self.assertGreater(report.loc[report.group == "survival", "splits"].sum(), 0)
        self.assertAlmostEqual(report.importance.sum(), 1)
        self.assertEqual(len(candidate), len(passengers) - N)

    def test_outer_labels_excluded(self):
        builder = AllFeatures()
        train, targets = np.arange(700), np.arange(700, N)
        _, expected = builder.fit_predict(train, targets)
        from unittest.mock import patch
        changed = y.copy()
        changed.iloc[targets] = 1 - changed.iloc[targets]
        with patch(__package__ + ".boosting_all.y", changed):
            _, actual = builder.fit_predict(train, targets)
        np.testing.assert_array_equal(expected, actual)
