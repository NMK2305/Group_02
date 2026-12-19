"""Dual information correlation reduction and propagation, DCRN equations 4–11."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models.igae import IGAETrace, LayerOutputs
from ..models.layers import propagate


def correlation_loss(
    first: Tensor, second: Tensor, *, diagonal_scale: float = 1.0
) -> Tensor:
    """Penalize disagreement of matched rows and similarity of distinct rows.

    With row-normalized U and V, the squared norm of U Vᵀ equals the inner
    product of UᵀU and VᵀV. This evaluates all node pairs without an N² tensor.
    The expanded equation 5 uses scale 1, equation 8 uses 1/d.

    Args:
        first: Rows of the first view, shape (M, d), M >= 2.
        second: Matching rows of the second view, shape (M, d).
        diagonal_scale: Weight of the diagonal (matched-row) term.

    Returns:
        Scalar loss: diagonal_scale * mean (1 - S_ii)^2 plus the mean squared
        off-diagonal cosine similarity.

    Raises:
        ValueError: If the shapes differ or there are fewer than two rows.
    """
    if first.shape != second.shape or first.ndim != 2 or len(first) < 2:
        raise ValueError(
            "Correlation requires two matching matrices with at least two rows"
        )
    u = F.normalize(first, dim=1)
    v = F.normalize(second, dim=1)
    diagonal = (u * v).sum(dim=1)
    energy = ((u.T @ u) * (v.T @ v)).sum()
    off = (energy - diagonal.square().sum()).clamp_min(0)
    n = len(u)
    return diagonal_scale * (1 - diagonal).square().mean() + off / (n * (n - 1))


def readout(z: Tensor, order: Tensor, groups: int) -> Tensor:
    """Average a fixed partition of N nodes into K groups and return d × K.

    Args:
        z: Node embeddings, shape (N, d).
        order: Fixed permutation of the N nodes that defines the groups.
        groups: Number of groups K, with 1 <= K <= N.

    Returns:
        Group means arranged as columns, shape (d, K).

    Raises:
        ValueError: If order has the wrong length or K is out of range.
    """
    if not 1 <= groups <= len(z) or order.shape != (len(z),):
        raise ValueError("Expected a node order of length N and 1 <= K <= N")
    blocks = torch.tensor_split(z[order], groups)
    return torch.stack([block.mean(0) for block in blocks], dim=1)


def feature_correlation(
    first: Tensor,
    second: Tensor,
    order: Tensor,
    groups: int,
    *,
    weighting: str = "expanded",
) -> Tensor:
    """Apply equations 6–8 with the same readout partition for both views.

    Args:
        first: Embeddings of the first view, shape (N, d).
        second: Embeddings of the second view, shape (N, d).
        order: Fixed node permutation shared by both readouts.
        groups: Number of readout groups K.
        weighting: "expanded" scales the diagonal by 1/d (equation 8);
            "balanced" uses weight 1.

    Returns:
        Scalar feature-level correlation reduction loss.

    Raises:
        ValueError: If weighting is unknown.
    """
    if weighting not in ("expanded", "balanced"):
        raise ValueError("Unknown feature weighting")
    return correlation_loss(
        readout(first, order, groups),
        readout(second, order, groups),
        diagonal_scale=1 / first.size(1) if weighting == "expanded" else 1.0,
    )


def propagation_loss(z: Tensor, row_adj: Tensor) -> Tensor:
    """Mean Jensen-Shannon divergence of row distributions for Z and ÃZ.

    Args:
        z: Fused embeddings, shape (N, d).
        row_adj: Row-normalized adjacency with self-loops, shape (N, N).

    Returns:
        Scalar JSD between softmax(Z) and softmax(Ã Z), averaged over nodes.
    """
    # Preserve the original autograd accumulation order for checkpoint replays.
    log_p = F.log_softmax(z, dim=1)
    log_q = F.log_softmax(propagate(row_adj, z), dim=1)
    return _jsd_from_logs(log_p, log_q)


def _jsd_from_logs(log_p: Tensor, log_q: Tensor) -> Tensor:
    log_mid = torch.logaddexp(log_p, log_q) - math.log(2)
    return 0.5 * (
        F.kl_div(log_mid, log_p, log_target=True, reduction="batchmean")
        + F.kl_div(log_mid, log_q, log_target=True, reduction="batchmean")
    )


def _stack_loss(stacks: list[LayerOutputs]) -> Tensor:
    """Average aligned logits across views before taking each divergence."""
    graphs, activations = zip(*stacks, strict=True)
    losses = []
    for depth in zip(*activations, strict=True):
        propagated = [propagate(a, h) for a, h in zip(graphs, depth, strict=True)]
        logits = torch.stack(depth).mean(0)
        neighbors = torch.stack(propagated).mean(0)
        losses.append(_jsd_from_logs(logits.log_softmax(1), neighbors.log_softmax(1)))
    return torch.stack(losses).sum()


def layer_propagation_loss(trace: IGAETrace) -> Tensor:
    """Sum symmetric JSD over IGAE encoder and decoder depths, once per depth.

    Args:
        trace: Activations recorded during the forward pass, with one or two
            encoder stacks and one decoder stack.

    Returns:
        Scalar sum of per-layer Jensen-Shannon divergences.

    Raises:
        ValueError: If the trace does not have the expected stacks.
    """
    if len(trace.encoders) not in (1, 2) or len(trace.decoders) != 1:
        raise ValueError("Expected one or two encoders and one consensus decoder")
    return _stack_loss(trace.encoders) + _stack_loss(trace.decoders)
