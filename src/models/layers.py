"""Graph operations for already-normalized dense or sparse adjacency matrices."""

import torch
from torch import Tensor, nn


def propagate(adj: Tensor, x: Tensor) -> Tensor:
    """Aggregate node rows of x with the supplied graph, without adding more loops.

    Args:
        adj: Normalized adjacency, dense or sparse, shape (N, N).
        x: Node rows, shape (N, d).

    Returns:
        adj @ x, shape (N, d).
    """
    if adj.layout == torch.strided:
        return adj @ x
    return torch.sparse.mm(adj, x)


class GraphConvolution(nn.Module):
    """Graph convolution with an optional tanh before aggregation.

    For linear layers, apply the narrower multiplication first. A nonlinear
    projection must be evaluated before multiplying by the graph.
    """

    def __init__(
        self, in_features: int, out_features: int, *, tanh_before: bool = False
    ):
        super().__init__()
        self.tanh_before = tanh_before
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        """Return one vector per node given dense features and normalized adjacency.

        Args:
            x: Node features, shape (N, in_features).
            adj: Normalized adjacency, shape (N, N).

        Returns:
            Aggregated projection, shape (N, out_features).
        """
        if self.tanh_before:
            return propagate(adj, (x @ self.weight).tanh())
        if self.weight.shape[1] <= self.weight.shape[0]:
            return propagate(adj, x @ self.weight)
        return propagate(adj, x) @ self.weight
