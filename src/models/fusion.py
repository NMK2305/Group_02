"""Local and global structure-attribute fusion, DFCN equations 6–9."""

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .layers import propagate


def _attend(rows: Tensor, local: Tensor) -> Tensor:
    """Use unscaled dot products and normalize each query over every node."""
    weights = (rows @ local.T).softmax(dim=1)
    return weights @ local


class Fusion(nn.Module):
    """Learn the attribute weight and the strength of the global residual.

    Splitting queries into blocks preserves global attention. Recompute block
    probabilities in backward to avoid saving an N by N matrix for gradients.
    """

    def __init__(
        self, block_size: int = 1024, *, node_shape: tuple[int, int] | None = None
    ):
        super().__init__()
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        if node_shape is not None and min(node_shape) < 1:
            raise ValueError("Node and latent dimensions must be positive")
        self.alpha = nn.Parameter(torch.full(node_shape or (), 0.5))
        self.graph_weight = (
            None if node_shape is None else nn.Parameter(torch.full(node_shape, 0.5))
        )
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        z_ae: Tensor,
        z_igae: Tensor,
        adj: Tensor,
        *,
        stage: str = "full",
        node_ids: Tensor | slice = slice(None),
    ) -> Tensor:
        """Return a branch mixture, its local propagation or the full residual.

        Args:
            z_ae: Autoencoder embeddings, shape (N, k).
            z_igae: IGAE embeddings, shape (N, k).
            adj: Normalized adjacency used for local propagation, shape (N, N).
            stage: "mixed" stops after weighting the branches, "local" after
                propagation, "full" adds the global self-attention residual.
            node_ids: Original node IDs selecting rows of node-specific weights.

        Returns:
            Fused embeddings, shape (N, k).

        Raises:
            ValueError: If stage is unknown or node weights do not match the rows.
        """
        if stage not in ("mixed", "local", "full"):
            raise ValueError("Fusion stage must be mixed, local or full")
        if self.graph_weight is None:
            mixed = self.alpha * z_ae + (1 - self.alpha) * z_igae
        else:
            # Both learned tables are indexed in the original graph's row order.
            attribute = self.alpha[node_ids]
            if attribute.shape != z_ae.shape:
                raise ValueError(
                    "Node-specific fusion needs matching original node IDs"
                )
            mixed = attribute * z_ae + self.graph_weight[node_ids] * z_igae
        if stage == "mixed":
            return mixed
        local = propagate(adj, mixed)
        if stage == "local":
            return local
        if len(local) <= self.block_size:
            global_context = _attend(local, local)
        else:
            blocks = []
            for rows in local.split(self.block_size):
                if local.requires_grad:
                    context = checkpoint(_attend, rows, local, use_reentrant=False)
                else:
                    context = _attend(rows, local)
                blocks.append(context)
            global_context = torch.cat(blocks)
        return local + self.beta * global_context
