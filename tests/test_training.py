"""Label-free optimizer, minibatch, and checkpoint integration tests."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans

from src.data import load_dataset, normalize_adjacency
from src.evaluate import evaluate_embeddings
from src.losses import target_distribution
from src.train import (
    TrainConfig,
    _batches,
    fine_tune,
    graph_tensors,
    load_pretrained,
    train_dfcn,
)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.features = np.array(
            [
                [1, 0, 1],
                [1, 0, 0],
                [0, 1, 0],
                [0, 1, 1],
                [1, 1, 0],
                [0, 0, 1],
                [1, 1, 1],
            ],
            dtype=np.float32,
        )
        self.adj = sparse.csr_matrix(
            (np.ones(6), ([0, 1, 2, 3, 3, 4], [1, 0, 3, 2, 4, 3])), shape=(7, 7)
        )
        self.kwargs = dict(
            ae_hidden=(6,), graph_hidden=(5,), latent_dim=2, block_size=3
        )
        self.config = TrainConfig(
            pretrain_epochs=3,
            joint_epochs=2,
            finetune_epochs=3,
            target_interval=2,
            n_init=2,
            lr=0.001,
        )

    def fit(self, config, **options):
        return train_dfcn(
            self.features,
            self.adj,
            2,
            seed=13,
            config=config,
            model_kwargs=self.kwargs,
            **options,
        )

    def test_tensors_and_batches_preserve_ids_and_edges(self):
        x, a = graph_tensors(sparse.csr_matrix(self.features), self.adj)
        self.assertTrue(a.is_sparse)
        expected = normalize_adjacency(self.adj, mode="symmetric").toarray()
        np.testing.assert_allclose(a.to_dense().numpy(), expected)
        for graph in (a, a.to_dense()):
            seen = []
            for ids, xb, ab in _batches(x, graph, 3, torch.Generator().manual_seed(7)):
                seen.extend(ids.tolist())
                torch.testing.assert_close(xb, x[ids])
                torch.testing.assert_close(ab, a.to_dense()[ids][:, ids])
            self.assertEqual(sorted(seen), list(range(len(x))))

    def test_stages_targets_and_final_embedding(self):
        with patch(
            "src.train.target_distribution", wraps=target_distribution
        ) as refresh:
            result = self.fit(self.config)
        self.assertEqual(refresh.call_count, 2)
        self.assertFalse(result.model.training)
        self.assertEqual(result.embedding.shape, (7, 2))
        history = result.loss_history
        for name, count in [("ae", 3), ("igae", 3), ("joint", 2), ("finetune", 3)]:
            self.assertEqual(len(history[name]), count)
            self.assertTrue(np.isfinite(history[name]).all())
        np.testing.assert_allclose(
            history["finetune"],
            np.array(history["reconstruction"])
            + self.config.kl_weight * np.array(history["kl"]),
            rtol=1e-6,
        )
        x, a = graph_tensors(self.features, self.adj)
        with torch.no_grad():
            np.testing.assert_allclose(
                result.embedding, result.model.encode(x, a).z.numpy()
            )
        for param in result.model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_seeded_minibatches_are_reproducible_and_targets_global(self):
        config = replace(self.config, batch_size=3, mean_losses=True)
        with patch(
            "src.train.target_distribution", wraps=target_distribution
        ) as refresh:
            first = self.fit(config)
        self.assertEqual(refresh.call_count, 2)
        for call in refresh.call_args_list:
            self.assertEqual(call.args[0].shape, (7, 2))
        second = self.fit(config)
        np.testing.assert_allclose(first.embedding, second.embedding)
        self.assertEqual(first.loss_history, second.loss_history)

    def test_checkpoint_is_before_fine_tuning_and_replays(self):
        x, a = graph_tensors(self.features, self.adj)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pretrain" / "demo.pt"
            result = self.fit(self.config, pretrained_path=path)
            model = load_pretrained(path)
        with torch.no_grad():
            z = model.encode(x, a).z.numpy()
        init = KMeans(n_clusters=2, n_init=2, random_state=13).fit(z)
        np.testing.assert_allclose(
            model.centers.detach().numpy(), init.cluster_centers_
        )
        self.assertFalse(torch.equal(model.centers, result.model.centers))
        fine_tune(model, x, a, self.config, seed=13)
        for trained, replayed in zip(result.model.parameters(), model.parameters()):
            torch.testing.assert_close(trained, replayed)

    def test_learns_three_separated_components(self):
        n = 10
        adj = sparse.block_diag([np.ones((n, n)) - np.eye(n)] * 3, format="csr")
        x = np.repeat(np.eye(3), n, axis=0)
        x += np.random.default_rng(24).normal(0, 0.1, x.shape)
        result = train_dfcn(
            x,
            adj,
            3,
            seed=7,
            config=TrainConfig(
                pretrain_epochs=15, joint_epochs=25, finetune_epochs=20, lr=0.003
            ),
            model_kwargs=dict(ae_hidden=(12,), graph_hidden=(12,), latent_dim=5),
        )
        for stage in ("ae", "igae", "joint"):
            losses = result.loss_history[stage]
            self.assertLess(losses[-1], losses[0])
        labels = np.repeat(np.arange(3), n)
        self.assertEqual(
            evaluate_embeddings(result.embedding, labels, 3, seed=7)["ari"], 1.0
        )

    def test_invalid_inputs(self):
        for kwargs in (
            {"batch_size": 0},
            {"target_interval": 0},
            {"lr": float("nan")},
            {"kl_weight": -1},
            {"joint_epochs": -1},
        ):
            with self.assertRaises(ValueError):
                TrainConfig(**kwargs)
        with self.assertRaisesRegex(ValueError, "Adjacency"):
            graph_tensors(self.features[:2], self.adj)
        with self.assertRaisesRegex(ValueError, "Cluster count"):
            train_dfcn(self.features, self.adj, 8, seed=2, config=self.config)

    @unittest.skipUnless(os.environ.get("DCRN_TEST_DATA") == "1", "requires local DBLP")
    def test_dblp_training_smoke(self):
        graph = load_dataset("dblp", offline=True)
        result = train_dfcn(
            graph.features,
            graph.adjacency,
            graph.spec.classes,
            seed=0,
            config=TrainConfig(
                pretrain_epochs=1, joint_epochs=1, finetune_epochs=1, n_init=2
            ),
            model_kwargs=dict(ae_hidden=(16,), graph_hidden=(16,), latent_dim=8),
        )
        self.assertEqual(result.embedding.shape, (4057, 8))
        scores = evaluate_embeddings(
            result.embedding, graph.labels, graph.spec.classes, seed=0, n_init=2
        )
        self.assertTrue(np.isfinite(list(scores.values())).all())
