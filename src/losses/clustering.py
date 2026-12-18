"""DFCN triplet self-supervision, equations 10–12."""

import torch
from torch import Tensor
from torch.nn import functional as F

from ..models.dfcn import Embeddings


def soft_assignments(
    z: Tensor, centers: Tensor, *, dof: float = 1.0, unit_vectors: bool = False
) -> Tensor:
    """Compute Student-t assignments, optionally comparing directions only.

    Args:
        z: Node embeddings, shape (N, k).
        centers: Cluster centers, shape (C, k).
        dof: Degrees of freedom of the Student-t kernel.
        unit_vectors: L2-normalize embeddings and centers first.

    Returns:
        Soft assignment matrix Q, shape (N, C), rows summing to one.

    Raises:
        ValueError: If dof is not positive.
    """
    if dof <= 0:
        raise ValueError("Student-t degrees of freedom must be positive")
    if unit_vectors:
        z = F.normalize(z, dim=1)
        centers = F.normalize(centers, dim=1)
    distance_sq = (z[:, None] - centers[None, :]).square().sum(dim=2)
    logits = -0.5 * (dof + 1) * torch.log1p(distance_sq / dof)
    return logits.softmax(dim=1)


@torch.no_grad()
def target_distribution(q: Tensor) -> Tensor:
    """Sharpen fused assignments, correct cluster frequency and freeze the target.

    Args:
        q: Soft assignments, shape (N, C).

    Returns:
        Target distribution P with p_ij proportional to q_ij^2 / sum_i q_ij,
        rows summing to one, computed without gradients.
    """
    weights = q.square() / q.sum(dim=0).clamp_min(torch.finfo(q.dtype).tiny)
    return weights / weights.sum(dim=1, keepdim=True)


def triplet_kl(
    embeddings: Embeddings,
    centers: Tensor,
    target: Tensor,
    *,
    mean: bool = False,
    unit_vectors: bool = False,
    mode: str = "mixture",
) -> Tensor:
    """Compare the target to the mean assignment or average three branch KLs.

    Sum over nodes per DFCN equation 12, or divide by N when mean=True.

    Args:
        embeddings: AE, IGAE and fused embeddings.
        centers: Cluster centers, shape (C, k).
        target: Frozen target distribution P, shape (N, C).
        mean: Average over nodes instead of summing.
        unit_vectors: Compare directions only in the assignments.
        mode: "mixture" averages the three assignments before the log;
            "branches" averages their logs.

    Returns:
        Scalar KL(P || Q).

    Raises:
        ValueError: If mode is unknown.
    """
    q, q_ae, q_igae = (
        soft_assignments(z, centers, unit_vectors=unit_vectors)
        for z in (embeddings.z, embeddings.z_ae, embeddings.z_igae)
    )
    tiny = torch.finfo(q.dtype).tiny
    if mode == "mixture":
        mixture = (q + q_ae + q_igae) / 3
        log_q = mixture.clamp_min(tiny).log()
    elif mode == "branches":
        log_q = torch.stack((q, q_ae, q_igae)).clamp_min(tiny).log().mean(0)
    else:
        raise ValueError("KL mode must be mixture or branches")
    return F.kl_div(log_q, target.detach(), reduction="batchmean" if mean else "sum")


def ae_consistency(z: Tensor, reference: Tensor, *, mean: bool = False) -> Tensor:
    """Half squared distance to fixed unit AE rows, summed or averaged over nodes.

    Args:
        z: Current AE embeddings, shape (N, k).
        reference: Fixed unit-length AE rows, shape (N, k).
        mean: Average over nodes instead of summing.

    Returns:
        Scalar consistency penalty.
    """
    drift = 0.5 * (F.normalize(z, dim=1) - reference.detach()).square().sum(dim=1)
    return drift.mean() if mean else drift.sum()
