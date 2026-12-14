"""Checks on DCRN losses, graph distortion, metrics and the model on tiny inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from src import model as losses
from src import utils as graph
from src.metrics import evaluate, match_clusters
from src.model import DCRN


def ring(n: int) -> sparse.csr_matrix:
    """Binary symmetric ring graph without loops."""
    rows = np.arange(n)
    a = sparse.coo_matrix((np.ones(n), (rows, (rows + 1) % n)), shape=(n, n)).tocsr()
    a = a.maximum(a.T)
    a.data[:] = 1
    return a.astype(np.float32)


class LossTests(unittest.TestCase):
    def test_correlation_identity_is_zero_for_orthonormal_rows(self):
        eye = torch.eye(5)
        self.assertAlmostEqual(losses.correlation_to_identity(eye, eye).item(), 0.0, places=6)

    def test_collapsed_embedding_is_penalized(self):
        z = torch.ones(6, 3)
        # Diagonal term 0, every off-diagonal cosine equals 1: loss = 0 + 1.
        self.assertAlmostEqual(losses.scr_loss(z, z).item(), 1.0, places=5)

    def test_diagonal_and_off_diagonal_weighted_equally(self):
        # Swapped views give S = [[0, 1], [1, 0]]: diagonal term 1 + off-diagonal term 1.
        a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        b = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        self.assertAlmostEqual(losses.correlation_to_identity(a, b).item(), 2.0, places=5)

    def test_readout_shape_and_mean(self):
        z = torch.arange(12.0).reshape(6, 2)
        r = losses.readout(z, 3)
        self.assertEqual(r.shape, (2, 3))
        torch.testing.assert_close(r[:, 0], z[:2].mean(0))

    def test_jsd_properties(self):
        p = torch.randn(4, 5)
        self.assertAlmostEqual(losses.jsd(p, p).item(), 0.0, places=6)
        q = torch.randn(4, 5)
        self.assertAlmostEqual(losses.jsd(p, q).item(), losses.jsd(q, p).item(), places=6)
        self.assertLessEqual(losses.jsd(p, q).item(), np.log(2) + 1e-6)

    def test_target_distribution_rows_sum_to_one(self):
        q = torch.softmax(torch.randn(7, 3), 1)
        torch.testing.assert_close(losses.target_distribution(q).sum(1), torch.ones(7))


class GraphTests(unittest.TestCase):
    def test_remove_edges_keeps_symmetry_and_count(self):
        a = ring(10)
        z = np.random.default_rng(0).normal(size=(10, 4))
        for mode in ("similarity", "random"):
            m = graph.remove_edges(a, 0.2, mode=mode, embedding=z, seed=1)
            self.assertEqual((m != m.T).nnz, 0)
            self.assertEqual(m.nnz // 2, 8)
            self.assertEqual(m.diagonal().sum(), 0)

    def test_similarity_mode_drops_least_similar_edge(self):
        a = ring(4)
        z = np.array([[1, 0], [1, 0.1], [-1, 0], [1, -0.1]], dtype=float)
        m = graph.remove_edges(a, 0.25, mode="similarity", embedding=z)
        # Edges 1-2 and 2-3 tie at the lowest similarity; the stable sort drops 1-2.
        self.assertEqual(m[1, 2], 0)
        self.assertEqual(m[2, 3], 1)

    def test_ppr_rows_sum_to_one_on_regular_graph(self):
        a = ring(6)
        s = sparse.csr_matrix(a + sparse.eye(6)) / 3.0
        d = graph.ppr_diffusion(s, 0.2)
        torch.testing.assert_close(d.sum(1), torch.ones(6), atol=1e-5, rtol=0)


class MetricTests(unittest.TestCase):
    def test_permuted_clusters_score_perfectly(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        pred = np.array([2, 2, 0, 0, 1, 1])
        np.testing.assert_array_equal(match_clusters(y, pred), y)
        for value in evaluate(y, pred).values():
            self.assertAlmostEqual(value, 100.0)


class ModelTests(unittest.TestCase):
    def test_forward_shapes_and_backward(self):
        torch.manual_seed(0)
        n, d, k = 12, 8, 3
        x = torch.rand(n, d)
        a = ring(n)
        adj = graph.to_torch_sparse((a + sparse.eye(n)) / 3.0)
        model = DCRN(d, k, n_z=4)
        out = model([(x, adj), (x, adj.to_dense())], adj)
        self.assertEqual(out["z"].shape, (n, 4))
        self.assertEqual(out["q"].shape, (n, k))
        torch.testing.assert_close(out["q"].sum(1), torch.ones(n))
        loss = (
            losses.reconstruction_loss(out, x, adj @ x, adj)
            + losses.clustering_loss(out)
            + losses.scr_loss(*out["z_views"], index=torch.arange(5))
            + losses.fcr_loss(*out["z_views"], k)
            + losses.propagation_regularization(out["z"], adj)
        )
        loss.backward()
        self.assertTrue(all(p.grad is not None for n_, p in model.named_parameters() if n_ != "centers"))


if __name__ == "__main__":
    unittest.main()


class TrainSmokeTests(unittest.TestCase):
    """Run the full training loop on a synthetic graph without downloads."""

    def test_train_all_view_modes(self):
        from types import SimpleNamespace
        from unittest import mock

        from src import model as T

        rng = np.random.default_rng(0)
        n = 30
        labels = np.repeat(np.arange(3), 10).astype(np.int64)
        features = sparse.csr_matrix(rng.random((n, 6)).astype(np.float32) + labels[:, None])
        fake = SimpleNamespace(
            features=features, adjacency=ring(n), labels=labels, spec=SimpleNamespace(sha256="0" * 64)
        )
        tiny = dict(epochs=3, eval_every=2, ae_epochs=1, igae_epochs=1, joint_epochs=1, n_z=4)
        with mock.patch.object(T, "load_dataset", return_value=fake), \
                mock.patch.object(T, "CHECKPOINT_DIR", Path(tempfile.mkdtemp())):
            for kw in (
                dict(view_mode="single", use_scr=False, use_fcr=False),
                dict(view_mode="paper"),
                dict(view_mode="paper", edge_mode="random", resample_noise=True, node_sample=8),
                dict(view_mode="same", pretrain=False),
            ):
                result = T.train(T.Config(dataset="toy", **tiny, **kw))
                self.assertEqual(set(result["final"]), {"ACC", "NMI", "ARI", "F1"})
                self.assertEqual(result["history"][-1]["epoch"], 3)
