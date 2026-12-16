"""DCRN graph distortion, equations 1–3. Inputs follow the loader's node order."""

import math

import numpy as np
import torch
from scipy import sparse
from torch import Tensor


def corrupt_features(x: Tensor, std: float, generator: torch.Generator) -> Tensor:
    """Multiply each attribute by an independent Gaussian factor of mean one."""
    if not math.isfinite(std) or std < 0:
        raise ValueError("Noise standard deviation must be finite and nonnegative")
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
    return x * (1 + std * noise)


def mask_edges(
    adjacency: sparse.csr_matrix,
    embedding: np.ndarray,
    fraction: float = 0.1,
    *,
    mode: str = "similarity",
    seed: int = 0,
) -> sparse.csr_matrix:
    """Remove the lowest-cosine undirected links, or the same count at random.

    Supply the original binary, symmetric, loop-free graph and clean pretrained
    embedding. Return a new graph, before adding self-loops or normalizing.
    """
    if not 0 <= fraction <= 1 or mode not in ("similarity", "random"):
        raise ValueError("Expected a fraction in [0, 1] and similarity or random mode")
    if embedding.ndim != 2 or adjacency.shape != (len(embedding), len(embedding)):
        raise ValueError("Embedding rows must match the graph")
    edges = sparse.triu(adjacency, k=1, format="coo")
    count = round(fraction * edges.nnz)
    if mode == "random":
        indices = np.random.default_rng(seed).choice(edges.nnz, count, replace=False)
    else:
        lengths = np.linalg.norm(embedding, axis=1, keepdims=True)
        unit = embedding / np.maximum(lengths, 1e-12)
        scores = np.einsum("ij,ij->i", unit[edges.row], unit[edges.col])
        indices = np.argsort(scores, kind="stable")[:count]
    edges.data[indices] = 0
    kept = edges.tocsr()
    kept.eliminate_zeros()
    return kept + kept.T


def ppr_diffusion(symmetric: Tensor, alpha: float) -> Tensor:
    """Solve equation 3 once for a symmetrically normalized graph with loops."""
    if not 0 < alpha <= 1:
        raise ValueError("Teleport probability must be in (0, 1]")
    system = symmetric.to_dense() * (alpha - 1)
    system.diagonal().add_(1)
    rhs = torch.eye(len(system), device=system.device, dtype=system.dtype)
    return torch.linalg.solve(system, rhs.mul_(alpha))
