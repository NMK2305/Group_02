"""Numerical checks against small, direct DFCN equations."""

import unittest

import torch
from torch.nn import functional as F

from src.losses import (
    graph_losses,
    reconstruction_loss,
    soft_assignments,
    target_distribution,
    triplet_kl,
)
from src.losses.reconstruction import adjacency_error
from src.models import DFCN, Embeddings
from src.models.fusion import Fusion
from src.models.igae import reconstruct_adjacency
from src.models.layers import GraphConvolution


class BackboneTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(13)
        self.x = torch.randn(7, 3, generator=generator, dtype=torch.double)
        self.adj = torch.eye(7, dtype=torch.double)
        self.adj[:2, :2] = 0.5

    def test_graph_layer_projects_and_propagates_on_either_side(self):
        for width in (2, 5):
            layer = GraphConvolution(3, width).double()
            expected = self.adj @ self.x @ layer.weight
            for a in (self.adj, self.adj.to_sparse()):
                torch.testing.assert_close(layer(self.x, a), expected)

    def test_fusion_with_blocked_backward_matches_full_attention(self):
        a = self.x.clone().requires_grad_()
        b = self.x.flip(0).requires_grad_()
        fusion = Fusion(block_size=3).double()
        torch.testing.assert_close(fusion(a, b, self.adj), self.adj @ ((a + b) / 2))
        with torch.no_grad():
            fusion.alpha.fill_(0.32)
            fusion.beta.fill_(0.75)
        local = self.adj @ (fusion.alpha * a + (1 - fusion.alpha) * b)
        expected = local + fusion.beta * ((local @ local.T).softmax(dim=1) @ local)
        actual = fusion(a, b, self.adj.to_sparse())
        torch.testing.assert_close(actual, expected)
        inputs = (a, b, fusion.alpha, fusion.beta)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), inputs),
            torch.autograd.grad(expected.square().sum(), inputs),
        )
        with torch.no_grad():
            torch.testing.assert_close(fusion(a, b, self.adj), expected)

    def test_both_decoders_receive_consensus(self):
        model = DFCN(3, 2, ae_hidden=(6,), graph_hidden=(4,), latent_dim=2).double()
        adj = self.adj.to_sparse()
        out = model(self.x, adj)
        self.assertEqual(out.z.shape, (7, 2))
        self.assertEqual(out.x_hat.shape, self.x.shape)
        self.assertEqual(out.z_hat.shape, self.x.shape)
        torch.testing.assert_close(out.x_hat, model.ae.decoder(out.z))
        torch.testing.assert_close(out.z_hat, model.igae.decoder(out.z, adj))
        torch.testing.assert_close(
            out.adj_hat, out.z_igae @ out.z_igae.T + out.z_hat @ out.z_hat.T
        )
        weighted, structure = graph_losses(out.z_igae, out.z_hat, self.x, adj)
        torch.testing.assert_close(
            weighted, (out.z_hat - self.adj @ self.x).square().sum() / 14
        )
        torch.testing.assert_close(
            structure, (out.adj_hat - self.adj).square().sum() / 14
        )
        expected = F.mse_loss(out.x_hat, self.x) + weighted + 0.1 * structure
        torch.testing.assert_close(reconstruction_loss(out, self.x, adj), expected)
        torch.testing.assert_close(
            reconstruction_loss(out, self.x, adj, mean=True),
            F.mse_loss(out.x_hat, self.x)
            + F.mse_loss(out.z_hat, self.adj @ self.x)
            + 0.1 * F.mse_loss(out.adj_hat, self.adj),
        )

    def test_shared_view_encoding_can_decode_an_average(self):
        model = DFCN(3, 2, ae_hidden=(6,), graph_hidden=(4,), latent_dim=2).double()
        first = model.encode(self.x, self.adj)
        second = model.encode(self.x * 1.1, torch.eye(7, dtype=torch.double))
        fused = Embeddings(
            (first.z_ae + second.z_ae) / 2,
            (first.z_igae + second.z_igae) / 2,
            (first.z + second.z) / 2,
        )
        out = model.decode(fused, self.adj)
        grads = torch.autograd.grad(
            reconstruction_loss(out, self.x, self.adj), (first.z, second.z)
        )
        torch.testing.assert_close(*grads)
        self.assertGreater(grads[0].abs().sum().item(), 0)

    def test_gram_identity_and_gradients_on_wide_and_tall_features(self):
        for x in (self.x, self.x.repeat(1, 3)):
            for adj in (self.adj, self.adj.to_sparse()):
                z = x[:, :2].clone().requires_grad_()
                decoded = x.clone().requires_grad_()
                error = adjacency_error(z, decoded, adj)
                direct = (reconstruct_adjacency(z, decoded) - self.adj).square().sum()
                torch.testing.assert_close(error, direct)
                torch.testing.assert_close(
                    torch.autograd.grad(error, (z, decoded)),
                    torch.autograd.grad(direct, (z, decoded)),
                )

    def test_triplet_kl_is_kl_to_the_mean_assignment(self):
        centers = torch.tensor([[0.0], [2.0]], requires_grad=True)
        z = torch.tensor([[0.0], [1.0], [2.0]], requires_grad=True)
        a = torch.tensor([[1.0], [0.0], [0.0]], requires_grad=True)
        b = torch.tensor([[2.0], [2.0], [1.0]], requires_grad=True)
        q = soft_assignments(z, centers)
        torch.testing.assert_close(
            q, torch.tensor([[5 / 6, 1 / 6], [0.5, 0.5], [1 / 6, 5 / 6]])
        )
        target = target_distribution(q)
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(
            target, torch.tensor([[25 / 26, 1 / 26], [0.5, 0.5], [1 / 26, 25 / 26]])
        )
        views = Embeddings(a, b, z)
        mixture = (q + q[[1, 0, 0]] + q[[2, 2, 1]]) / 3
        expected = (target * (target / mixture).log()).sum()
        kl = triplet_kl(views, centers, target)
        torch.testing.assert_close(kl, expected)
        torch.testing.assert_close(
            triplet_kl(views, centers, target, mean=True), expected / 3
        )
        for grad in torch.autograd.grad(kl, (a, b, z, centers)):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_target_accounts_for_unequal_cluster_mass(self):
        q = torch.tensor([[0.8, 0.2], [0.6, 0.4]])
        weights = q.square() / torch.tensor([1.4, 0.6])
        torch.testing.assert_close(
            target_distribution(q), weights / weights.sum(1, keepdim=True)
        )
