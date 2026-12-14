"""Full-graph readout equations, seed pairing and a small frozen-model fit."""

import unittest

import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize

from scripts.diagnose_readout import summarize
from src.models import DFCN
from src.readout import graph_readouts
from src.train import graph_tensors


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(7).random((12, 6), dtype=np.float32)
        self.x[-1] = 0
        self.graph = sparse.diags([np.ones(11)] * 2, [-1, 1], format="csr")
        self.graph[-1, -2] = self.graph[-2, -1] = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.model = DFCN(6, 2, latent_dim=3, ae_hidden=(8,), graph_hidden=(5,))
        self.encoded = self.model.encode(*graph_tensors(self.x, self.graph))

    def test_two_hops_and_equal_blocks(self):
        original = self.encoded.z.detach().clone()
        views = graph_readouts(
            sparse.csr_matrix(self.x),
            self.graph,
            self.encoded.z_ae,
            z_fused=self.encoded.z,
            seed=1,
        )
        ae_only = graph_readouts(
            sparse.csr_matrix(self.x), self.graph, self.encoded.z_ae, seed=1
        )
        np.testing.assert_allclose(ae_only["ae_pca"], views["ae_pca"], atol=1e-6)
        self.assertNotIn("fused_pca", ae_only)
        walk = self.graph.toarray() + np.eye(len(self.x))
        walk /= walk.sum(1, keepdims=True)
        for key, tensor in [("ae", self.encoded.z_ae), ("fused", self.encoded.z)]:
            z = walk @ walk @ normalize(tensor.detach().numpy())
            expected = normalize(z - z.mean(0))
            np.testing.assert_allclose(views["graph_" + key], expected, atol=1e-5)
            np.testing.assert_allclose(views[key + "_pca"][:, :3], expected, atol=1e-5)
            np.testing.assert_array_equal(
                views[key + "_pca"][:, 3:], views["graph_pca"]
            )

        # The PCA signs can differ. Compare the complete matrix of inner products.
        h = walk @ walk @ normalize(self.x)
        u, s, _ = np.linalg.svd(h - h.mean(0), full_matrices=False)
        reference = normalize(u[:, :3] * s[:3])
        pca = views["graph_pca"]
        np.testing.assert_allclose(pca @ pca.T, reference @ reference.T, atol=1e-5)
        torch.testing.assert_close(self.encoded.z, original)
        self.assertTrue(all(np.isfinite(v).all() for v in views.values()))

    def test_misaligned_nodes_rejected(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            graph_readouts(
                sparse.csr_matrix(self.x[:-1]), self.graph, self.encoded.z_ae, seed=0
            )

    def test_pairing_checks(self):
        row = dict(
            dataset="abc",
            dataset_sha256="hash",
            checkpoint_sha256="first",
            seed=0,
            variant="raw",
            acc=0.6,
            ari=0.3,
            nmi=0.4,
            macro_f1=0.5,
        )
        other = dict(row, variant="l2")
        self.assertEqual(list(summarize([row, other], [0]))[0]["acc_mean_pct"], 60)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            list(summarize([row, dict(other, checkpoint_sha256="other")], [0]))
        with self.assertRaisesRegex(ValueError, "Seed mismatch"):
            list(summarize([row, other], [0, 1]))
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            list(summarize([row, row], [0]))
