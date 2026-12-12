"""Reconstruction terms for the AE, IGAE and fused DFCN model."""

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models.dfcn import BackboneOutput
from ..models.layers import propagate


def adjacency_error(z_igae: Tensor, z_hat: Tensor, adj: Tensor) -> Tensor:
    """Return the squared Frobenius error against normalized adjacency.

    For H = [Z_IGAE, Z_hat], expand ||H H^T - A||² into ||H^T H||²,
    -2 tr(H^T A H) and ||A||². This keeps a sparse A sparse and avoids
    allocating reconstructed N by N matrices on large graphs.
    """
    h = torch.cat((z_igae, z_hat), dim=1)
    if h.size(1) > h.size(0):
        # A small graph can have many more features than nodes.
        return (h @ h.T - adj.to_dense()).square().sum()
    if adj.layout == torch.strided:
        values = adj
    elif adj.layout == torch.sparse_coo:
        values = adj.coalesce().values()
    else:
        values = adj.values()
    gram_norm = (h.T @ h).square().sum()
    cross = (h * propagate(adj, h)).sum()
    return (gram_norm - 2 * cross + values.square().sum()).clamp_min(0)


def graph_losses(
    z_igae: Tensor, z_hat: Tensor, x: Tensor, adj: Tensor, *, mean: bool = False
) -> tuple[Tensor, Tensor]:
    """Return weighted-attribute and adjacency losses for normalized adj.

    DFCN equations 4–5 divide both squared norms by twice the node count.
    Set mean=True for elementwise MSE as described by DCRN.
    """
    weighted = (z_hat - propagate(adj, x)).square().sum()
    structure = adjacency_error(z_igae, z_hat, adj)
    if mean:
        return weighted / x.numel(), structure / adj.numel()
    return weighted / (2 * len(x)), structure / (2 * len(x))


def reconstruction_loss(
    output: BackboneOutput,
    x: Tensor,
    adj: Tensor,
    *,
    adjacency_weight: float = 0.1,
    mean: bool = False,
) -> Tensor:
    """Combine AE MSE with the two IGAE terms, weighting only graph reconstruction."""
    weighted, structure = graph_losses(output.z_igae, output.z_hat, x, adj, mean=mean)
    return F.mse_loss(output.x_hat, x) + weighted + adjacency_weight * structure
