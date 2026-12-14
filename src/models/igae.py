"""Improved graph autoencoder for DFCN."""

from torch import Tensor, nn

from .layers import GraphConvolution


class _GraphStack(nn.Module):
    """Apply the same normalized graph at each depth."""

    def __init__(self, widths: tuple[int, ...], activation: str):
        super().__init__()
        if activation not in ("relu", "tanh"):
            raise ValueError("graph_activation must be relu or tanh")
        self.activation = nn.ReLU() if activation == "relu" else nn.Tanh()
        self.layers = nn.ModuleList(
            GraphConvolution(left, right) for left, right in zip(widths, widths[1:])
        )

    def forward(self, x: Tensor, adj: Tensor) -> Tensor:
        """Transform x with the selected activation between graph layers."""
        for i, layer in enumerate(self.layers):
            x = layer(self.activation(x) if i else x, adj)
        return x


class IGAE(nn.Module):
    """Symmetric graph encoder and decoder with a linear embedding and output."""

    def __init__(
        self,
        input_dim: int,
        hidden: tuple[int, ...],
        latent_dim: int,
        *,
        activation: str = "relu",
    ):
        super().__init__()
        widths = (input_dim, *hidden, latent_dim)
        self.encoder = _GraphStack(widths, activation)
        self.decoder = _GraphStack(widths[::-1], activation)

    def forward(self, x: Tensor, adj: Tensor) -> tuple[Tensor, Tensor]:
        """Return graph embeddings and reconstructed weighted node attributes."""
        z = self.encoder(x, adj)
        return z, self.decoder(z, adj)


def reconstruct_adjacency(z_igae: Tensor, z_hat: Tensor) -> Tensor:
    """Materialize both inner products for inspection on small graphs only."""
    return z_igae @ z_igae.T + z_hat @ z_hat.T
