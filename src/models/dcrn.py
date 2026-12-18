"""Two graph views share one pretrained DFCN and one pair of decoders."""

from dataclasses import dataclass

from torch import Tensor, nn

from .dfcn import DFCN, BackboneOutput, Embeddings
from .igae import IGAETrace


@dataclass(frozen=True)
class TwoViewOutput:
    """Per-view fused codes for DICR and the decoded consensus for REC and KL."""

    views: tuple[Embeddings, Embeddings]
    consensus: BackboneOutput

    @property
    def first(self) -> Tensor:
        """Fused embedding of the first view (masked edges), shape (N, k)."""
        return self.views[0].z

    @property
    def second(self) -> Tensor:
        """Fused embedding of the second view (PPR diffusion), shape (N, k)."""
        return self.views[1].z


class DCRN(nn.Module):
    """Wrap a joint DFCN checkpoint without duplicating its trainable parameters."""

    def __init__(self, backbone: DFCN):
        super().__init__()
        self.backbone = backbone

    def encode_views(
        self,
        x1: Tensor,
        masked: Tensor,
        x2: Tensor,
        diffused: Tensor,
        *,
        trace: IGAETrace | None = None,
    ) -> tuple[Embeddings, Embeddings]:
        """Encode node-aligned views with the same parameters and distinct graphs.

        Args:
            x1: Noisy features of the first view, shape (N, d).
            masked: Normalized edge-masked adjacency A^m.
            x2: Noisy features of the second view, shape (N, d).
            diffused: PPR diffusion matrix A^d.
            trace: Optional recorder of IGAE activations.

        Returns:
            Tuple of Embeddings, one per view.

        Raises:
            ValueError: If the two feature matrices differ in shape.
        """
        if x1.shape != x2.shape:
            raise ValueError("Both views must have the same feature shape")
        return self.backbone.encode(x1, masked, trace=trace), self.backbone.encode(
            x2, diffused, trace=trace
        )

    def forward(
        self,
        x1: Tensor,
        masked: Tensor,
        x2: Tensor,
        diffused: Tensor,
        original: Tensor,
        *,
        trace: IGAETrace | None = None,
    ) -> TwoViewOutput:
        """Average the two embeddings (equation 9) and decode on the original graph.

        Args:
            x1: Noisy features of the first view, shape (N, d).
            masked: Normalized edge-masked adjacency A^m.
            x2: Noisy features of the second view, shape (N, d).
            diffused: PPR diffusion matrix A^d.
            original: Normalized original adjacency used by the decoders.
            trace: Optional recorder of IGAE activations.

        Returns:
            TwoViewOutput with per-view embeddings for DICR and the decoded
            consensus for the reconstruction and KL losses.
        """
        a, b = self.encode_views(x1, masked, x2, diffused, trace=trace)
        combined = Embeddings(
            (a.z_ae + b.z_ae) / 2, (a.z_igae + b.z_igae) / 2, (a.z + b.z) / 2
        )
        return TwoViewOutput(
            (a, b), self.backbone.decode(combined, original, trace=trace)
        )
