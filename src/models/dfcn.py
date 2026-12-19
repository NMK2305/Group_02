"""Deep Fusion Clustering Network backbone for single or shared graph encoders."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .autoencoder import Autoencoder
from .fusion import Fusion
from .igae import IGAE, IGAETrace, reconstruct_adjacency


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
    sigmoid_adjacency: bool = False
    block_size: int = 1024

    @property
    def adj_hat(self) -> Tensor:
        """Compute dense reconstructed adjacency on demand for small graphs."""
        return reconstruct_adjacency(
            self.z_igae, self.z_hat, sigmoid=self.sigmoid_adjacency
        )


class DFCN(nn.Module):
    """DFCN with shared latent coordinates and trainable cluster centers.

    input_dim is the preprocessed feature width. n_clusters comes from metadata.
    The two hidden width sequences configure symmetric encoder/decoder pairs.
    tanh_before activates projections before aggregation, including the final
    decoder projection. node_count enables independent per-node fusion weights.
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
        ae_negative_slope: float = 0.0,
        node_count: int | None = None,
        sigmoid_adjacency: bool = False,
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
            ae_negative_slope=ae_negative_slope,
            node_count=node_count,
            sigmoid_adjacency=sigmoid_adjacency,
        )
        self.sigmoid_adjacency = sigmoid_adjacency
        self.ae = Autoencoder(input_dim, ae_hidden, latent_dim, slope=ae_negative_slope)
        self.igae = IGAE(
            input_dim, graph_hidden, latent_dim, activation=graph_activation
        )
        shape = None if node_count is None else (node_count, latent_dim)
        self.fusion = Fusion(block_size, node_shape=shape)
        # K-means replaces the initial values after reconstruction pretraining.
        self.centers = nn.Parameter(torch.zeros(n_clusters, latent_dim))

    def encode(
        self,
        x: Tensor,
        adj: Tensor,
        *,
        trace: IGAETrace | None = None,
        fusion_stage: str = "full",
        node_ids: Tensor | slice = slice(None),
    ) -> Embeddings:
        """Encode one graph view without decoding or using labels.

        For diagnostic readouts, stop at the weighted branch mixture ("mixed")
        or after propagation ("local"). Both skip the global attention step.

        Args:
            x: Node features, shape (N, input_dim).
            adj: Normalized adjacency of this view, shape (N, N).
            trace: Optional recorder of IGAE layer activations.
            fusion_stage: "mixed", "local" or "full"; see Fusion.forward.
            node_ids: Original node IDs for node-specific fusion weights.

        Returns:
            Embeddings with z_ae, z_igae and fused z, each of shape (N, latent_dim).
        """
        z_ae = self.ae.encoder(x)
        z_igae = self.igae.encoder(x, adj, record=trace.encoders if trace else None)
        z = self.fusion(z_ae, z_igae, adj, stage=fusion_stage, node_ids=node_ids)
        return Embeddings(z_ae, z_igae, z)

    def decode(
        self, embeddings: Embeddings, adj: Tensor, *, trace: IGAETrace | None = None
    ) -> BackboneOutput:
        """Use the consensus embedding as the input to both decoders.

        Args:
            embeddings: Branch and fused embeddings to decode.
            adj: Normalized adjacency used by the IGAE decoder.
            trace: Optional recorder of IGAE decoder activations.

        Returns:
            BackboneOutput with the embeddings, reconstructed features x_hat and
            reconstructed A X (z_hat).
        """
        z = embeddings.z
        return BackboneOutput(
            embeddings.z_ae,
            embeddings.z_igae,
            z,
            self.ae.decoder(z),
            self.igae.decoder(z, adj, record=trace.decoders if trace else None),
            self.sigmoid_adjacency,
            self.fusion.block_size,
        )

    def forward(
        self,
        x: Tensor,
        adj: Tensor,
        *,
        node_ids: Tensor | slice = slice(None),
        trace: IGAETrace | None = None,
    ) -> BackboneOutput:
        """Return all node representations and reconstructions for a single graph.

        Args:
            x: Node features, shape (N, input_dim).
            adj: Normalized adjacency, shape (N, N).
            node_ids: Original node IDs for node-specific fusion weights.
            trace: Optional recorder of IGAE activations.

        Returns:
            BackboneOutput from encode followed by decode.
        """
        return self.decode(
            self.encode(x, adj, node_ids=node_ids, trace=trace), adj, trace=trace
        )
