"""Equation-level checks and paired training tests for the DCRN integration."""

import math
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from src.augmentations import corrupt_features, mask_edges, ppr_diffusion
from src.dcrn_gradients import gradient_snapshot
from src.losses.dicr import (
    correlation_loss,
    feature_correlation,
    layer_propagation_loss,
    propagation_loss,
    readout,
)
from src.models import DCRN, DFCN
from src.models.igae import IGAETrace
from src.train import TrainConfig, adjacency_tensor, fine_tune, graph_tensors, pretrain
from src.train_dcrn import VARIANTS, DCRNConfig, train_dcrn


def chain(n):
    return sparse.diags([1, 1], [-1, 1], shape=(n, n), format="csr", dtype=np.float32)


class ViewTests(unittest.TestCase):
    def test_mask_uses_existing_edges_once_and_preserves_node_order(self):
        adj = chain(5)
        z = np.array([[1, 0], [1, 0], [-1, 0], [-1, 1], [0, 1]], dtype=np.float32)
        actual = mask_edges(adj, z, 0.25)
        expected = adj.toarray()
        expected[1, 2] = expected[2, 1] = 0
        np.testing.assert_array_equal(actual.toarray(), expected)
        self.assertEqual(adj.nnz, 8)
        self.assertEqual(mask_edges(adj, z, 1).nnz, 0)
        self.assertEqual(mask_edges(adj, z, 0).nnz, 8)
        random = mask_edges(adj, z, 0.5, mode="random", seed=7)
        self.assertEqual(random.nnz, 4)
        self.assertEqual((random != random.T).nnz, 0)
        self.assertEqual(
            (random != mask_edges(adj, z, 0.5, mode="random", seed=7)).nnz, 0
        )
        self.assertEqual((random.multiply(adj) != random).nnz, 0)

    def test_diffusion_solves_ppr_and_preserves_isolated_node(self):
        adj = sparse.block_diag((chain(3), np.zeros((1, 1))), format="csr")
        sym = adjacency_tensor(adj)
        original = sym.to_dense()
        dense = original.clone()
        eye = torch.eye(4)
        for alpha in (0.1, 0.2, 1.0):
            result = ppr_diffusion(sym, alpha)
            torch.testing.assert_close(
                (eye - (1 - alpha) * original) @ result, alpha * eye
            )
            torch.testing.assert_close(result[-1], eye[-1])
            torch.testing.assert_close(result, ppr_diffusion(dense, alpha))
            torch.testing.assert_close(dense, original)

    def test_feature_noise_independent_reproducible_and_multiplicative(self):
        x = torch.arange(24, dtype=torch.float32).view(8, 3)
        rng = torch.Generator().manual_seed(7)
        a, b = (corrupt_features(x, 0.1, rng) for _ in range(2))
        self.assertFalse(torch.equal(a, b))
        self.assertEqual(a[0, 0].item(), 0)
        torch.testing.assert_close(a, corrupt_features(x, 0.1, rng.manual_seed(7)))
        torch.testing.assert_close(x, corrupt_features(x, 0, rng))


class DICRTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(14)
        self.pair = tuple(
            torch.randn(7, 4, generator=rng, dtype=torch.float64, requires_grad=True)
            for _ in range(2)
        )

    def dense(self, a, b, scale=1.0):
        matrix = F.normalize(a) @ F.normalize(b).T
        off = matrix[~torch.eye(len(a), dtype=torch.bool)]
        return scale * (matrix.diagonal() - 1).square().mean() + off.square().mean()

    def test_sample_correlation_and_gradients_match_explicit_matrix(self):
        actual = correlation_loss(*self.pair)
        expected = self.dense(*self.pair)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, self.pair),
            torch.autograd.grad(expected, self.pair),
        )

    def test_feature_diagonal_coefficient_and_shared_partition(self):
        order = torch.tensor([3, 0, 5, 6, 2, 4, 1])

        def direct(x):
            return torch.stack(
                [x[[3, 0, 5]].mean(0), x[[6, 2]].mean(0), x[[4, 1]].mean(0)], dim=1
            )

        a, b = map(direct, self.pair)
        torch.testing.assert_close(readout(self.pair[0], order, 3), a)
        for mode, scale in (("expanded", 0.25), ("balanced", 1.0)):
            actual = feature_correlation(*self.pair, order, 3, weighting=mode)
            torch.testing.assert_close(actual, self.dense(a, b, scale))

    def test_jsd_matches_probabilities_with_gradient_through_propagation(self):
        z = self.pair[0]
        row = adjacency_tensor(chain(len(z)), normalization="row").double()
        p, q = z.softmax(1), (row.to_dense() @ z).softmax(1)
        m = (p + q) / 2
        expected = 0.5 * (p * (p / m).log() + q * (q / m).log()).sum(1).mean()
        actual = propagation_loss(z, row)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, z), torch.autograd.grad(expected, z)
        )
        torch.testing.assert_close(
            propagation_loss(z, torch.eye(len(z), dtype=z.dtype)), z.new_zeros(())
        )


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(13).normal(size=(9, 5)).astype("float32")
        self.adj = chain(9)
        self.features, self.sym = graph_tensors(self.x, self.adj)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.net = DFCN(
                5,
                3,
                latent_dim=4,
                ae_hidden=(6,),
                graph_hidden=(6,),
                node_count=9,
                graph_activation="tanh_before",
                sigmoid_adjacency=True,
                block_size=4,
            )
        self.base = TrainConfig(
            pretrain_epochs=1,
            joint_epochs=1,
            finetune_epochs=2,
            mean_losses=True,
            n_init=2,
        )
        pretrain(self.net, self.features, self.sym, self.base, seed=3)
        self.cfg = DCRNConfig(epochs=2, edge_drop=0.25)

    def test_one_shared_backbone_decodes_average_on_clean_graph(self):
        model = DCRN(self.net)
        self.assertEqual(list(model.parameters()), list(self.net.parameters()))
        x = self.features
        first = self.net.encode(x, self.sym)
        second = self.net.encode(x * 2, torch.eye(len(x)))
        out = model(x, self.sym, x * 2, torch.eye(len(x)), self.sym)
        for field in ("z", "z_ae", "z_igae"):
            torch.testing.assert_close(
                getattr(out.consensus, field),
                (getattr(first, field) + getattr(second, field)) / 2,
            )
        torch.testing.assert_close(
            out.consensus.z_hat, self.net.igae.decoder(out.consensus.z, self.sym)
        )
        torch.testing.assert_close(out.first, first.z)
        torch.testing.assert_close(out.second, second.z)

    def test_six_layer_loss_and_gradients_match_explicit_symmetric_jsd(self):
        # Two distinct operators distinguish averaging propagated states from
        # propagating the mean state over one of the two graphs.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            net = DFCN(
                5,
                3,
                latent_dim=4,
                ae_hidden=(6,),
                graph_hidden=(6, 7),
                graph_activation="tanh_before",
            ).double()
        x, adj = self.features.double(), self.sym.double()
        ppr = ppr_diffusion(adj, 0.2)
        trace = IGAETrace()
        out = DCRN(net)(x, adj, 2 * x, ppr, adj, trace=trace)
        self.assertEqual(
            [len(h) for _, h in trace.encoders + trace.decoders], [3, 3, 3]
        )
        self.assertIs(trace.encoders[0][1][-1], out.views[0].z_igae)
        self.assertIs(trace.decoders[0][1][-1], out.consensus.z_hat)

        def divergence(a, b):
            p, q = a.softmax(1), b.softmax(1)
            mid = (p + q) / 2
            return (p * (p / mid).log() + q * (q / mid).log()).sum(1).mean() / 2

        u, v = x, 2 * x
        expected = 0
        for layer in net.igae.encoder.layers:
            u, v = layer(u, adj), layer(v, ppr)
            expected += divergence((u + v) / 2, (adj.to_dense() @ u + ppr @ v) / 2)
        h = out.consensus.z
        for layer in net.igae.decoder.layers:
            h = layer(h, adj)
            expected += divergence(h, adj.to_dense() @ h)
        actual = layer_propagation_loss(trace)
        torch.testing.assert_close(actual, expected)
        params = tuple(net.igae.parameters())
        gradients = torch.autograd.grad(actual, params, retain_graph=True)
        self.assertTrue(all(g.norm() > 0 for g in gradients))
        torch.testing.assert_close(gradients, torch.autograd.grad(expected, params))

    def test_fused_updates_replay_original_autograd_order(self):
        # Reordering the two paths through z can round their accumulated
        # float32 gradients differently when reconstruction and KL also use z.
        def reference(z, adj):
            p = F.log_softmax(z, dim=1)
            q = F.log_softmax(torch.sparse.mm(adj, z), dim=1)
            mid = torch.logaddexp(p, q) - math.log(2)
            return 0.5 * sum(
                F.kl_div(mid, log_prob, reduction="batchmean", log_target=True)
                for log_prob in (p, q)
            )

        def fit():
            return train_dcrn(
                deepcopy(self.net), self.x, self.adj, seed=3, config=self.cfg
            )

        with patch("src.train_dcrn.propagation_loss", reference):
            old = fit()
        run = fit()
        self.assertEqual(run.loss_history, old.loss_history)
        for a, b in zip(run.model.parameters(), old.model.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_layer_placement_is_inert_at_zero_weight(self):
        for name in ("Baseline-P", "Baseline-P-D"):
            cfg = replace(self.cfg, variant=name, gamma=0)
            a, b = [
                train_dcrn(
                    deepcopy(self.net),
                    self.x,
                    self.adj,
                    seed=3,
                    config=replace(cfg, propagation_mode=mode),
                )
                for mode in ("fused", "layers")
            ]
            self.assertNotEqual(
                a.loss_history["propagation"], b.loss_history["propagation"]
            )
            self.assertEqual(a.loss_history["total"], b.loss_history["total"])
            np.testing.assert_array_equal(a.embedding, b.embedding)

    def test_branch_correlation_uses_independent_weights_and_shared_readout(self):
        cfg = replace(self.cfg, epochs=1, branch_weights=(0.01, 10, 0.5, 0.5))
        order = torch.randperm(len(self.x), generator=torch.Generator().manual_seed(3))
        noise = torch.Generator().manual_seed(3)
        first = corrupt_features(self.features, cfg.noise_std, noise)
        second = corrupt_features(self.features, cfg.noise_std, noise)
        initial = self.net.encode(self.features, self.sym).z.detach().numpy()
        masked = adjacency_tensor(mask_edges(self.adj, initial, cfg.edge_drop))
        a, b = DCRN(self.net).encode_views(
            first, masked, second, ppr_diffusion(self.sym, cfg.alpha)
        )
        sample = 0.01 * correlation_loss(a.z_ae, b.z_ae) + 10 * correlation_loss(
            a.z_igae, b.z_igae
        )
        feature = (
            feature_correlation(a.z_ae, b.z_ae, order, 3)
            + feature_correlation(a.z_igae, b.z_igae, order, 3)
        ) / 2
        fit = train_dcrn(deepcopy(self.net), self.x, self.adj, seed=3, config=cfg)
        self.assertEqual(sample.item(), fit.loss_history["sample"][0])
        self.assertEqual(feature.item(), fit.loss_history["feature"][0])

    def test_baseline_replays_existing_dfcn_for_both_kl_modes(self):
        for mode in ("mixture", "branches"):
            cfg = replace(self.cfg, variant="Baseline", kl_mode=mode)
            ref = deepcopy(self.net)
            history = fine_tune(
                ref, self.features, self.sym, replace(self.base, kl_mode=mode), seed=3
            )
            with patch("src.train_dcrn.ppr_diffusion", side_effect=AssertionError):
                run = train_dcrn(
                    deepcopy(self.net), self.x, self.adj, seed=3, config=cfg
                )
            self.assertEqual(run.loss_history["total"], history["finetune"])
            np.testing.assert_array_equal(
                run.embedding, ref.encode(self.features, self.sym).z.detach().numpy()
            )

    def test_all_ablation_terms_and_weighted_objective(self):
        for variant, active in VARIANTS.items():
            cfg = replace(self.cfg, variant=variant, gamma=123.0, kl_weight=7.0)
            history = train_dcrn(
                deepcopy(self.net), self.x, self.adj, seed=3, config=cfg
            ).loss_history
            self.assertEqual(set(history), {"total", "kl", "reconstruction", *active})
            self.assertEqual(len(history["total"]), 2)
            for i, loss in enumerate(history["total"]):
                expected = history["reconstruction"][i] + 7 * history["kl"][i]
                for term in active:
                    expected += history[term][i] * (123 if term == "propagation" else 1)
                self.assertAlmostEqual(loss, expected, places=5)

    def test_gradient_observer_preserves_updates_and_measures_joint_norm(self):
        model = deepcopy(self.net)
        epochs = []

        def probe(epoch, terms):
            epochs.append(epoch)
            before = [
                p.grad.clone() if p.grad is not None else None
                for p in model.parameters()
            ]
            stats = gradient_snapshot(model, terms, self.cfg)
            for p, old in zip(model.parameters(), before, strict=True):
                torch.testing.assert_close(p.grad, old, atol=0, rtol=0)
            for key in terms:
                weight = {"kl": 10, "propagation": 1000}.get(key, 1)
                self.assertAlmostEqual(
                    stats["weighted_" + key], weight * stats["raw_" + key]
                )
            other = (
                terms["reconstruction"]
                + 10 * terms["kl"]
                + terms["sample"]
                + terms["feature"]
            )
            for name, loss in (
                ("other_norm", other),
                ("total_norm", other + 1000 * terms["propagation"]),
            ):
                grads = torch.autograd.grad(
                    loss,
                    tuple(model.parameters()),
                    retain_graph=True,
                    allow_unused=True,
                )
                norm = (
                    torch.cat([g.flatten() for g in grads if g is not None])
                    .double()
                    .norm()
                    .item()
                )
                self.assertAlmostEqual(stats[name], norm, delta=norm * 1e-5)

        measured = train_dcrn(
            model, self.x, self.adj, seed=3, config=self.cfg, on_terms=probe
        )
        plain = train_dcrn(
            deepcopy(self.net), self.x, self.adj, seed=3, config=self.cfg
        )
        self.assertEqual(epochs, [1, 2])
        self.assertEqual(measured.loss_history, plain.loss_history)
        np.testing.assert_array_equal(measured.embedding, plain.embedding)
        for a, b in zip(model.parameters(), plain.model.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_gradient_orientation_and_zero_weight(self):
        net = torch.nn.Linear(2, 1)
        w = net.weight.flatten()
        terms = {"sample": w[0], "feature": -w[0] + 2 * w[1], "propagation": -w[1]}
        stats = gradient_snapshot(net, terms, replace(self.cfg, gamma=3))
        self.assertEqual(stats["other_norm"], 2)
        self.assertEqual(stats["total_norm"], 1)
        self.assertEqual(stats["propagation_ratio"], 1.5)
        self.assertEqual(stats["propagation_cosine"], -1)
        zero = gradient_snapshot(net, terms, replace(self.cfg, gamma=0))
        self.assertEqual(zero["raw_propagation"], 1)
        self.assertEqual(zero["propagation_ratio"], 0)
        self.assertIsNone(zero["propagation_cosine"])

    def test_two_view_controls_retain_the_same_views_and_noise(self):
        # With gamma zero the two propagation variants should take exactly
        # the same steps as their unregularized controls, including evaluation.
        for plain, with_prop in (
            ("TwoView", "TwoView-P"),
            ("Baseline-S", "TwoView-S-P"),
            ("Baseline-F", "TwoView-F-P"),
            ("Baseline-D", "Baseline-P-D"),
        ):
            with self.subTest(plain=plain):

                def fit(name):
                    return train_dcrn(
                        deepcopy(self.net),
                        self.x,
                        self.adj,
                        seed=3,
                        config=replace(self.cfg, variant=name, gamma=0),
                    )

                a, b = fit(plain), fit(with_prop)
                self.assertEqual(a.loss_history["total"], b.loss_history["total"])
                np.testing.assert_array_equal(a.embedding, b.embedding)
                self.assertIn("propagation", b.loss_history)
                self.assertNotIn("propagation", a.loss_history)

    def test_views_only_uses_the_full_models_first_forward_pass(self):
        def initial(name):
            result = train_dcrn(
                deepcopy(self.net),
                self.x,
                self.adj,
                seed=3,
                config=replace(self.cfg, variant=name, epochs=1),
            )
            return result.loss_history["reconstruction"][0]

        self.assertEqual(initial("TwoView"), initial("Baseline-P-D"))
        self.assertNotEqual(initial("TwoView"), initial("Baseline"))

    def test_final_embedding_uses_updated_weights_and_clean_features(self):
        net = deepcopy(self.net)
        x = self.features
        initial = net.encode(x, self.sym).z.detach().numpy()
        masked = adjacency_tensor(mask_edges(self.adj, initial, 0.25))
        diffused = ppr_diffusion(self.sym, 0.2)

        def embedding():
            return (
                ((net.encode(x, masked).z + net.encode(x, diffused).z) / 2)
                .detach()
                .numpy()
            )

        before = embedding()
        cfg = replace(self.cfg, epochs=1)
        result = train_dcrn(net, self.x, self.adj, seed=3, config=cfg)
        self.assertFalse(np.allclose(before, result.embedding))
        np.testing.assert_array_equal(result.embedding, embedding())
        again = train_dcrn(deepcopy(self.net), self.x, self.adj, seed=3, config=cfg)
        self.assertEqual(result.loss_history, again.loss_history)
        np.testing.assert_array_equal(result.embedding, again.embedding)

    def test_invalid_settings(self):
        for options in (
            dict(epochs=0),
            dict(propagation_mode="bad"),
            dict(branch_weights=(1, 2, 3)),
            dict(branch_weights=(1, 2, -1, 4)),
            dict(alpha=0),
            dict(readout_k=0),
            dict(gamma=float("nan")),
            dict(edge_drop=-0.1),
            dict(feature_weighting="other"),
        ):
            with self.assertRaises(ValueError):
                DCRNConfig(**options)
        with self.assertRaises(ValueError):
            train_dcrn(
                self.net,
                self.x,
                self.adj,
                seed=3,
                config=replace(self.cfg, readout_k=10),
            )
