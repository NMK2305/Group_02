"""Improved graph autoencoder for DFCN."""

from dataclasses import dataclass, field

from torch import Tensor, nn

from .layers import GraphConvolution

# A stack records its own graph and post-convolution activations in depth order.
LayerOutputs = tuple[Tensor, list[Tensor]]


@dataclass
class IGAETrace:
    """Optional activations from one forward pass, with one stack per view."""

    encoders: list[LayerOutputs] = field(default_factory=list)
    decoders: list[LayerOutputs] = field(default_factory=list)


class _GraphStack(nn.Module):
    """Apply the same normalized graph at each depth."""

    def __init__(
        self, widths: tuple[int, ...], activation: str, *, decoder: bool = False
    ):
        super().__init__()
        if activation not in ("relu", "tanh", "tanh_before"):
            raise ValueError("graph_activation must be relu, tanh or tanh_before")
        self.activation = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "tanh_before": nn.Identity(),
        }[activation]
        self.layers = nn.ModuleList(
            GraphConvolution(
                left,
                right,
                tanh_before=activation == "tanh_before"
                and (decoder or i < len(widths) - 2),
            )
            for i, (left, right) in enumerate(zip(widths, widths[1:]))
        )

    def forward(
        self, x: Tensor, adj: Tensor, *, record: list[LayerOutputs] | None = None
    ) -> Tensor:
        """Transform x with the selected activation between graph layers."""
        if record is not None:
            outputs = []
            record.append((adj, outputs))
        for i, layer in enumerate(self.layers):
            x = layer(self.activation(x) if i else x, adj)
            if record is not None:
                outputs.append(x)
        return x


class IGAE(nn.Module):
    """Graph autoencoder with a linear embedding and optional bounded decoder."""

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
        self.decoder = _GraphStack(widths[::-1], activation, decoder=True)

    def forward(self, x: Tensor, adj: Tensor) -> tuple[Tensor, Tensor]:
        """Return graph embeddings and reconstructed weighted node attributes."""
        z = self.encoder(x, adj)
        return z, self.decoder(z, adj)


def reconstruct_adjacency(
    z_igae: Tensor, z_hat: Tensor, *, sigmoid: bool = False
) -> Tensor:
    """Materialize both inner products for inspection on small graphs only."""
    encoder = z_igae @ z_igae.T
    decoder = z_hat @ z_hat.T
    if sigmoid:
        return encoder.sigmoid() + decoder.sigmoid()
    return encoder + decoder
