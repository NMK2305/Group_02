"""Attribute-only autoencoder with a symmetric decoder."""

from torch import Tensor, nn


def _mlp(widths: tuple[int, ...]) -> nn.Sequential:
    """Build a stack with ReLU hidden layers and a linear output."""
    layers = []
    for left, right in zip(widths, widths[1:]):
        if layers:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(left, right))
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    """Map input features through the hidden widths to a shared latent dimension."""

    def __init__(self, input_dim: int, hidden: tuple[int, ...], latent_dim: int):
        super().__init__()
        widths = (input_dim, *hidden, latent_dim)
        self.encoder = _mlp(widths)
        self.decoder = _mlp(widths[::-1])

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return attribute embeddings and their standalone reconstruction."""
        z = self.encoder(x)
        return z, self.decoder(z)
