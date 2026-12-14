"""Deep Fusion Clustering Network backbone for single or shared graph encoders."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .autoencoder import Autoencoder
from .fusion import Fusion
from .igae import IGAE, reconstruct_adjacency


@dataclass(frozen=True)
class Embeddings:
    """Attribute, graph and fused node vectors with a common latent width."""

    z_ae: Tensor
    z_igae: Tensor
    z: Tensor


@dataclass(frozen=True)
class BackboneOutput(Embeddings):
    """Decoder outputs for reconstructing X and normalized A @ X."""

    x_hat: Tensor
    z_hat: Tensor

    @property
    def adj_hat(self) -> Tensor:
        """Compute dense reconstructed adjacency on demand for small graphs."""
        return reconstruct_adjacency(self.z_igae, self.z_hat)


class DFCN(nn.Module):
    """DFCN with shared latent coordinates and trainable cluster centers.

    input_dim is the preprocessed feature width. n_clusters comes from metadata.
    The two hidden width sequences configure symmetric encoder/decoder pairs.
    graph_activation selects ReLU or tanh between graph convolutions.
    block_size controls fusion memory and does not change graph neighborhoods.
    """

    def __init__(
        self,
        input_dim: int,
        n_clusters: int,
        *,
        latent_dim: int = 20,
        ae_hidden: tuple[int, ...] = (256, 128),
        graph_hidden: tuple[int, ...] = (128, 64),
        graph_activation: str = "relu",
        block_size: int = 1024,
    ):
        super().__init__()
        if min(input_dim, n_clusters, latent_dim, *ae_hidden, *graph_hidden) < 1:
            raise ValueError("Model dimensions and cluster count must be positive")
        # Store the resolved options so defaults can change without breaking checkpoints.
        self.architecture = dict(
            input_dim=input_dim,
            n_clusters=n_clusters,
            latent_dim=latent_dim,
            ae_hidden=tuple(ae_hidden),
            graph_hidden=tuple(graph_hidden),
            graph_activation=graph_activation,
            block_size=block_size,
        )
        self.ae = Autoencoder(input_dim, ae_hidden, latent_dim)
        self.igae = IGAE(
            input_dim, graph_hidden, latent_dim, activation=graph_activation
        )
        self.fusion = Fusion(block_size)
        # K-means replaces the initial values after reconstruction pretraining.
        self.centers = nn.Parameter(torch.zeros(n_clusters, latent_dim))

    def encode(
        self, x: Tensor, adj: Tensor, *, fusion_stage: str = "full"
    ) -> Embeddings:
        """Encode one graph view without decoding or using labels.

        For diagnostic readouts, stop at the weighted branch mixture ("mixed")
        or after propagation ("local"). Both skip the global attention step.
        """
        z_ae = self.ae.encoder(x)
        z_igae = self.igae.encoder(x, adj)
        z = self.fusion(z_ae, z_igae, adj, stage=fusion_stage)
        return Embeddings(z_ae, z_igae, z)

    def decode(self, embeddings: Embeddings, adj: Tensor) -> BackboneOutput:
        """Use the consensus embedding as the input to both decoders."""
        z = embeddings.z
        return BackboneOutput(
            embeddings.z_ae,
            embeddings.z_igae,
            z,
            self.ae.decoder(z),
            self.igae.decoder(z, adj),
        )

    def forward(self, x: Tensor, adj: Tensor) -> BackboneOutput:
        """Return all node representations and reconstructions for a single graph."""
        return self.decode(self.encode(x, adj), adj)
