"""Two graph views share one pretrained DFCN and one pair of decoders."""

from dataclasses import dataclass

from torch import Tensor, nn

from .dfcn import BackboneOutput, DFCN, Embeddings


@dataclass(frozen=True)
class TwoViewOutput:
    """Per-view fused codes for DICR and the decoded consensus for REC and KL."""

    first: Tensor
    second: Tensor
    consensus: BackboneOutput


class DCRN(nn.Module):
    """Wrap a joint DFCN checkpoint without duplicating its trainable parameters."""

    def __init__(self, backbone: DFCN):
        super().__init__()
        self.backbone = backbone

    def encode_views(
        self, x1: Tensor, masked: Tensor, x2: Tensor, diffused: Tensor
    ) -> tuple[Embeddings, Embeddings]:
        """Encode node-aligned views with the same parameters and distinct graphs."""
        if x1.shape != x2.shape:
            raise ValueError("Both views must have the same feature shape")
        return self.backbone.encode(x1, masked), self.backbone.encode(x2, diffused)

    def forward(
        self, x1: Tensor, masked: Tensor, x2: Tensor, diffused: Tensor, original: Tensor
    ) -> TwoViewOutput:
        """Average the two embeddings (equation 9) and decode on the original graph."""
        a, b = self.encode_views(x1, masked, x2, diffused)
        combined = Embeddings(
            (a.z_ae + b.z_ae) / 2, (a.z_igae + b.z_igae) / 2, (a.z + b.z) / 2
        )
        return TwoViewOutput(a.z, b.z, self.backbone.decode(combined, original))
