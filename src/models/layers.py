"""Graph operations for already-normalized dense or sparse adjacency matrices."""

import torch
from torch import Tensor, nn


def propagate(adj: Tensor, x: Tensor) -> Tensor:
    """Aggregate node rows of x with the supplied graph, without adding more loops."""
    if adj.layout == torch.strided:
        return adj @ x
    return torch.sparse.mm(adj, x)


class GraphConvolution(nn.Module):
    """Linear graph convolution A @ X @ W from DFCN equations 1 and 2.

    Apply the narrower multiplication first. The surrounding network supplies
    the activation so the last graph layer can produce signed outputs.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        """Return one vector per node given dense features and normalized adjacency."""
        if self.weight.shape[1] <= self.weight.shape[0]:
            return propagate(adj, x @ self.weight)
        return propagate(adj, x) @ self.weight
