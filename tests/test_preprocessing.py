"""Numerical checks on small graphs with known answers."""

import unittest

import numpy as np
from scipy import sparse

from src.data import normalize_adjacency, preprocess_features
from src.data.preprocessing import canonical_adjacency


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.a = sparse.csr_matrix(
            [[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
        )

    def test_union_binary_and_preserved_isolates(self):
        raw = sparse.csr_matrix(
            [[4, 2, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
        )
        self.assertEqual((canonical_adjacency(raw) != self.a).nnz, 0)
        self.assertEqual(raw[0, 0], 4)

    def test_normalization(self):
        original = self.a.toarray()
        b = original + np.eye(4)
        scale = np.diag([1 / 3, 1 / 2, 1 / 2, 1])
        for mode, expected in [
            ("row", scale @ b),
            ("symmetric", np.sqrt(scale) @ b @ np.sqrt(scale)),
        ]:
            actual = normalize_adjacency(self.a, mode)
            self.assertTrue(sparse.isspmatrix_csr(actual))
            np.testing.assert_allclose(actual.toarray(), expected, atol=1e-7)
            np.testing.assert_allclose(
                normalize_adjacency(sparse.csr_matrix(b), mode).toarray(),
                expected,
                atol=1e-7,
            )
        np.testing.assert_array_equal(self.a.toarray(), original)

    def test_without_loops(self):
        a = normalize_adjacency(self.a, self_loops=False)
        np.testing.assert_array_equal(a.sum(axis=1).A1, [1, 1, 1, 0])

    def test_invalid_inputs(self):
        for bad in [[[1, 0]], [[-1]], [[float("nan")]]]:
            with self.assertRaises(ValueError):
                normalize_adjacency(sparse.csr_matrix(bad))
        with self.assertRaises(ValueError):
            normalize_adjacency(self.a, "bad")
        with self.assertRaises(ValueError):
            preprocess_features(self.a, n_components=4)
        with self.assertRaises(ValueError):
            preprocess_features(sparse.csr_matrix([[np.inf]]))

    def test_feature_normalization_and_seeded_pca(self):
        x = sparse.csr_matrix([[0, 0, 0], [1, 2, 0], [0, 0, 4], [3, 2, 1]])
        scaled = preprocess_features(x, row_normalize=True)
        np.testing.assert_allclose(scaled.sum(axis=1).A1, [0, 1, 1, 1])
        a = preprocess_features(x, n_components=2, seed=7)
        b = preprocess_features(x, n_components=2, seed=7)
        self.assertEqual(a.shape, (4, 2))
        np.testing.assert_allclose(a, b, atol=1e-6)
        np.testing.assert_allclose(a.mean(axis=0), 0, atol=1e-6)
