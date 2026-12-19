"""Examples with independently known label assignments and scores."""

import json
import unittest

import numpy as np
from sklearn.metrics import f1_score

from src.metrics import METRICS, evaluate_clustering, hungarian_matching


class MetricTests(unittest.TestCase):
    truth = [0, 0, 0, 1, 1, 1]

    def test_arbitrary_integer_ids_and_immutable_inputs(self):
        y = np.array([-1, -1, 17, 17])
        p = np.array([10**10, 10**10, -5, -5])
        before = y.copy(), p.copy()
        self.assertEqual(hungarian_matching(y, p), {10**10: -1, -5: 17})
        scores = evaluate_clustering(y, p)
        self.assertEqual(scores, dict.fromkeys(METRICS, 1.0))
        self.assertEqual(json.loads(json.dumps(scores)), scores)
        np.testing.assert_array_equal(y, before[0])
        np.testing.assert_array_equal(p, before[1])

    def test_imperfect_partition(self):
        scores = evaluate_clustering(self.truth, [7, 7, 3, 3, 3, 3])
        self.assertAlmostEqual(scores["acc"], 5 / 6)
        self.assertAlmostEqual(scores["macro_f1"], 0.8285714285714285)
        self.assertAlmostEqual(scores["nmi"], 0.47870397138568005)
        self.assertAlmostEqual(scores["ari"], 0.32432432432432434)

    def test_collapsed_prediction_keeps_missing_class_in_macro_f1(self):
        scores = evaluate_clustering(self.truth, [9] * 6)
        self.assertEqual(scores, dict(acc=0.5, nmi=0.0, ari=0.0, macro_f1=1 / 3))

    def test_extra_clusters_remain_separate_for_nmi_and_ari(self):
        y = [0, 0, 0, 1, 1, 1, 1]
        p = [3, 3, 7, 4, 4, 4, 9]
        self.assertEqual(hungarian_matching(y, p), {3: 0, 4: 1})
        scores = evaluate_clustering(y, p)
        self.assertAlmostEqual(scores["acc"], 5 / 7)
        self.assertAlmostEqual(
            scores["macro_f1"],
            f1_score(y, [0, 0, -1, 1, 1, 1, -1], labels=[0, 1], average="macro"),
        )
        merged = evaluate_clustering(y, [3, 3, 7, 4, 4, 4, 7])
        self.assertNotAlmostEqual(scores["nmi"], merged["nmi"])
        self.assertNotAlmostEqual(scores["ari"], merged["ari"])

    def test_tied_assignment_is_invariant_to_renaming(self):
        y = [0, 0, 0, 1, 1, 1, 1, 1]
        p = [0, 0, 1, 0, 0, 0, 1, 1]
        self.assertEqual(
            evaluate_clustering(y, p), evaluate_clustering(y, 1 - np.array(p))
        )

    def test_negative_ari_is_preserved(self):
        scores = evaluate_clustering([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(scores["ari"], -0.5)

    def test_invalid_labels(self):
        for invalid in ([], [1, 2], [[1] * 6], [0.5] * 6, ["x"] * 6, [np.nan] * 6):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate_clustering(self.truth, invalid)
