"""Dual information correlation reduction and propagation, DCRN equations 4–11."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models.layers import propagate


def correlation_loss(
    first: Tensor, second: Tensor, *, diagonal_scale: float = 1.0
) -> Tensor:
    """Penalize disagreement of matched rows and similarity of distinct rows.

    With row-normalized U and V, the squared norm of U Vᵀ equals the inner
    product of UᵀU and VᵀV. This evaluates all node pairs without an N² tensor.
    The expanded equation 5 uses scale 1, equation 8 uses 1/d.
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
    """Average a fixed partition of N nodes into K groups and return d × K."""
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
    """Apply equations 6–8 with the same readout partition for both views."""
    if weighting not in ("expanded", "balanced"):
        raise ValueError("Unknown feature weighting")
    return correlation_loss(
        readout(first, order, groups),
        readout(second, order, groups),
        diagonal_scale=1 / first.size(1) if weighting == "expanded" else 1.0,
    )


def propagation_loss(z: Tensor, row_adj: Tensor) -> Tensor:
    """Mean Jensen-Shannon divergence of row distributions for Z and ÃZ."""
    log_p = F.log_softmax(z, dim=1)
    log_q = F.log_softmax(propagate(row_adj, z), dim=1)
    log_mid = torch.logaddexp(log_p, log_q) - math.log(2)
    return 0.5 * (
        F.kl_div(log_mid, log_p, log_target=True, reduction="batchmean")
        + F.kl_div(log_mid, log_q, log_target=True, reduction="batchmean")
    )
