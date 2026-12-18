"""Attribute-only autoencoder with a symmetric decoder."""

from torch import Tensor, nn


def _mlp(widths: tuple[int, ...], slope: float) -> nn.Sequential:
    """Build a stack with optional negative slope and a linear output."""
    layers = []
    for left, right in zip(widths, widths[1:]):
        if layers:
            layers.append(nn.LeakyReLU(slope) if slope else nn.ReLU())
        layers.append(nn.Linear(left, right))
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    """Map input features through the hidden widths to a shared latent dimension."""

    def __init__(
        self,
        input_dim: int,
        hidden: tuple[int, ...],
        latent_dim: int,
        *,
        slope: float = 0.0,
    ):
        super().__init__()
        if not 0 <= slope < 1:
            raise ValueError("AE negative slope must be in [0, 1)")
        widths = (input_dim, *hidden, latent_dim)
        self.encoder = _mlp(widths, slope)
        self.decoder = _mlp(widths[::-1], slope)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return attribute embeddings and their standalone reconstruction.

        Args:
            x: Node features, shape (N, input_dim).

        Returns:
            Tuple (z, x_hat): latent codes (N, latent_dim) and reconstructed
            features (N, input_dim).
        """
        z = self.encoder(x)
        return z, self.decoder(z)
