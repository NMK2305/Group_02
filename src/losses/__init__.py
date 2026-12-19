"""Losses shared by the single-view backbone and two-view experiments."""

from .clustering import (
    ae_consistency,
    soft_assignments,
    target_distribution,
    triplet_kl,
)
from .reconstruction import graph_losses, reconstruction_loss

__all__ = [
    "ae_consistency",
    "graph_losses",
    "reconstruction_loss",
    "soft_assignments",
    "target_distribution",
    "triplet_kl",
]
