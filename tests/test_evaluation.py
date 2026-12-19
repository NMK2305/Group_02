"""Offline tests for embedding evaluation, aggregation and published comparisons."""

import os
import unittest

import numpy as np
from scipy import sparse

from src.data import load_dataset
from src.evaluate import (
    aggregate_results,
    cluster_embeddings,
    compare_with_paper,
    evaluate_embeddings,
    relative_error,
)
from src.metrics import METRICS, evaluate_clustering


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.run = dict(
            dataset="dblp",
            model="dcrn",
            config={"k": 4},
            seed=0,
            acc=0.76,
            nmi=0.5,
            ari=-0.1,
            macro_f1=0.6,
        )

    def test_dense_and_sparse_embeddings(self):
        x = np.array([[0, 0], [0, 1], [10, 10], [11, 10]], dtype=np.float32)
        for data in (x, sparse.csr_matrix(x)):
            scores = evaluate_embeddings(data, [7, 7, 4, 4], 2, seed=42, n_init=2)
            self.assertEqual(scores, dict.fromkeys(METRICS, 1.0))

    def test_aggregate_and_compare(self):
        runs = [self.run, dict(self.run, seed=1, acc=0.80)]
        summary = aggregate_results(runs, expected_seeds=range(2))
        self.assertEqual(summary["acc"]["n"], 2)
        self.assertAlmostEqual(summary["acc"]["mean"], 0.78)
        self.assertAlmostEqual(summary["acc"]["std"], 0.02)
        self.assertAlmostEqual(summary["ari"]["mean"], -0.1)
        comparison = compare_with_paper(summary, {"acc": 79.66, "nmi": 0})
        self.assertAlmostEqual(comparison["acc"]["gap_pp"], -1.66)
        self.assertAlmostEqual(
            comparison["acc"]["relative_error_pct"], 100 * 1.66 / 79.66
        )
        self.assertEqual(comparison["nmi"]["gap_pp"], 50)
        self.assertIsNone(comparison["nmi"]["relative_error_pct"])
        self.assertIsNone(comparison["ari"]["paper_pct"])
        self.assertIsNone(comparison["ari"]["gap_pp"])
        self.assertIsNone(comparison["ari"]["relative_error_pct"])
        self.assertAlmostEqual(relative_error(-0.1, -0.2), 50)

    def test_reject_bad_seed_sets(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            aggregate_results([self.run, self.run])
        with self.assertRaisesRegex(ValueError, "missing"):
            aggregate_results([self.run], expected_seeds=range(2))
        with self.assertRaisesRegex(ValueError, "unexpected"):
            aggregate_results([self.run], expected_seeds=[2])
        with self.assertRaises(ValueError):
            aggregate_results([])

    def test_reject_mixed_runs(self):
        for key, value in (
            ("dataset", "wiki"),
            ("model", "dfcn"),
            ("variant", "P"),
            ("config", {"k": 5}),
            ("source", "authors"),
            ("dataset_sha256", "abc"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                aggregate_results([self.run, dict(self.run, seed=1, **{key: value})])

    def test_reject_invalid_scores_and_missing_metrics(self):
        for field, value in (
            ("acc", 76),
            ("macro_f1", -1),
            ("nmi", np.nan),
            ("ari", np.inf),
            ("seed", True),
            ("acc", None),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                aggregate_results([dict(self.run, **{field: value})])
        del self.run["ari"]
        with self.assertRaisesRegex(ValueError, "ari"):
            aggregate_results([self.run])

    @unittest.skipUnless(os.environ.get("DCRN_TEST_DATA") == "1", "requires local DBLP")
    def test_dblp_smoke(self):
        graph = load_dataset("dblp", offline=True)
        predictions = cluster_embeddings(graph.features, graph.spec.classes, seed=0)
        self.assertEqual(predictions.shape, graph.labels.shape)
        self.assertEqual(np.unique(predictions).size, graph.spec.classes)
        scores = evaluate_clustering(graph.labels, predictions)
        renamed = evaluate_clustering(graph.labels, 100 - predictions)
        self.assertEqual(scores, renamed)
        self.assertTrue(all(np.isfinite(value) for value in scores.values()))
