"""Public behavior of the revised backbone and its optional ablations."""

import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy import sparse

from src.losses import graph_losses, triplet_kl
from src.models import DFCN, Embeddings
from src.train import (
    TrainConfig,
    fine_tune,
    graph_tensors,
    load_pretrained,
    revised_dblp,
    train_dfcn,
)


class RevisionTests(unittest.TestCase):
    def test_node_weights_follow_ids_and_are_independent(self):
        model = DFCN(3, 2, latent_dim=2, node_count=4)
        x = torch.eye(4, 3)
        a = torch.eye(4)
        with torch.no_grad():
            model.fusion.alpha[2] = torch.tensor([0.0, 2.0])
            model.fusion.graph_weight[2] = torch.tensor([1.0, 0.0])
        full = model.encode(x, a, fusion_stage="mixed")
        torch.testing.assert_close(full.z[2, 0], full.z_igae[2, 0])
        torch.testing.assert_close(full.z[2, 1], 2 * full.z_ae[2, 1])
        ids = torch.tensor([2, 0])
        small = model(x[ids], torch.eye(2), node_ids=ids)
        torch.testing.assert_close(small.z, full.z[ids])
        with self.assertRaisesRegex(ValueError, "node IDs"):
            model(x[ids], torch.eye(2))

    def test_bounded_decoder_and_blocked_sigmoid_loss(self):
        model = DFCN(
            2,
            2,
            latent_dim=2,
            graph_hidden=(3,),
            ae_hidden=(3,),
            ae_negative_slope=0.2,
            graph_activation="tanh_before",
            sigmoid_adjacency=True,
            block_size=2,
        ).double()
        x = torch.tensor([[1.0, -2.0], [3.0, 2.0], [0.0, 0.5]], dtype=torch.double)
        a = torch.tensor(
            [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.double
        )
        out = model(x, a.to_sparse())
        self.assertTrue((out.z_hat.abs() <= 1).all())
        z, h = out.z_igae, out.z_hat
        expected = (z @ z.T).sigmoid() + (h @ h.T).sigmoid()
        torch.testing.assert_close(out.adj_hat, expected)
        direct = (expected - a).square().mean()
        for adj in (a, a.to_sparse()):
            _, loss = graph_losses(z, h, x, adj, mean=True, sigmoid=True, block_size=2)
            torch.testing.assert_close(loss, direct)
            torch.testing.assert_close(
                torch.autograd.grad(loss, (z, h), retain_graph=True),
                torch.autograd.grad(direct, (z, h), retain_graph=True),
            )

    def test_branch_kl_penalizes_disagreement_when_the_mixture_matches(self):
        centers = torch.tensor([[0.0], [2.0]])
        views = Embeddings(
            torch.tensor([[0.0]]), torch.tensor([[2.0]]), torch.tensor([[1.0]])
        )
        target = torch.tensor([[0.5, 0.5]])
        self.assertAlmostEqual(triplet_kl(views, centers, target).item(), 0.0, places=6)
        # Two opposite 5:1 assignments, plus one exact match.
        self.assertAlmostEqual(
            triplet_kl(views, centers, target, mode="branches").item(),
            math.log(9 / 5) / 3,
            places=6,
        )

    def test_revised_schedule_checkpoint_replays_with_row_graph(self):
        adj = sparse.csr_matrix([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
        features = np.eye(3, dtype=np.float32)
        base, kwargs = revised_dblp(3)
        cfg = replace(
            base, pretrain_epochs=1, joint_epochs=2, finetune_epochs=2, ae_batch_size=2
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "revised.pt"
            fit = train_dfcn(
                features,
                adj,
                2,
                seed=3,
                config=cfg,
                model_kwargs=kwargs,
                pretrained_path=path,
            )
            m = load_pretrained(path)
        x, a = graph_tensors(features, adj, normalization=cfg.normalization)
        torch.testing.assert_close(a.to_dense().sum(1), torch.ones(3))
        self.assertEqual(m.architecture, fit.model.architecture)
        self.assertEqual(m.fusion.graph_weight.shape, (3, 20))
        self.assertGreater((m.fusion.graph_weight - 0.5).abs().sum().item(), 0.0)
        fine_tune(m, x, a, cfg, seed=3)
        np.testing.assert_allclose(m.encode(x, a).z.detach().numpy(), fit.embedding)

    def test_projection_precedes_propagation_and_embedding_stays_linear(self):
        model = DFCN(
            1,
            2,
            latent_dim=1,
            graph_hidden=(1,),
            ae_hidden=(1,),
            ae_negative_slope=0.2,
            graph_activation="tanh_before",
        )
        x = torch.tensor([[0.0], [4.0], [-1.0]])
        a = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
        # Hidden projections of 0 and 4 must be saturated separately.
        with torch.no_grad():
            for param in model.igae.parameters():
                param.fill_(1.0)
            for layer in model.ae.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.fill_(1.0)
                    layer.bias.zero_()
        out = model.encode(x, a)
        self.assertAlmostEqual(out.z_igae[0, 0].item(), math.tanh(4.0) / 2, places=6)
        self.assertAlmostEqual(out.z_ae[2, 0].item(), -0.2, places=6)
        self.assertAlmostEqual(out.z_igae[2, 0].item(), math.tanh(-1.0), places=6)

    def test_invalid_schedule_and_node_count(self):
        for bad in (
            dict(kl_mode="other"),
            dict(pretrain_lr=0),
            dict(ae_batch_size=-1),
            dict(normalization="other"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TrainConfig(**bad)
        config, options = revised_dblp(4)
        with self.assertRaisesRegex(ValueError, "node_count"):
            train_dfcn(
                np.eye(3), sparse.eye(3), 2, seed=1, config=config, model_kwargs=options
            )

    def test_legacy_checkpoint_with_no_revision_settings(self):
        model = DFCN(3, 2, ae_hidden=(4,), graph_hidden=(4,), latent_dim=2)
        params = dict(
            input_dim=3, n_clusters=2, ae_hidden=(4,), graph_hidden=(4,), latent_dim=2
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save(dict(model_kwargs=params, state_dict=model.state_dict()), path)
            loaded = load_pretrained(path)
        x, a = torch.eye(3), torch.eye(3)
        torch.testing.assert_close(loaded(x, a).z, model(x, a).z)
        self.assertIsNone(loaded.fusion.graph_weight)

    def test_minibatch_training_indexes_node_weights_in_both_stages(self):
        cfg, options = revised_dblp(7)
        cfg = replace(
            cfg, batch_size=3, pretrain_epochs=1, joint_epochs=1, finetune_epochs=1
        )
        result = train_dfcn(
            np.eye(7), sparse.eye(7), 2, seed=1, config=cfg, model_kwargs=options
        )
        self.assertTrue(np.isfinite(result.embedding).all())
        for table in (result.model.fusion.alpha, result.model.fusion.graph_weight):
            self.assertTrue(((table - 0.5).abs().sum(1) > 0).all())
