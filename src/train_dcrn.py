"""DCRN Algorithm 1, starting at the shared DFCN joint checkpoint."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from scipy import sparse

from .augmentations import corrupt_features, mask_edges, ppr_diffusion
from .losses import (
    reconstruction_loss,
    soft_assignments,
    target_distribution,
    triplet_kl,
)
from .losses.dicr import (
    correlation_loss,
    feature_correlation,
    layer_propagation_loss,
    propagation_loss,
)
from .models import DCRN, DFCN
from .models.igae import IGAETrace
from .train import TrainingResult, _step, adjacency_tensor, graph_tensors

# Table 4 and Figure 5. D denotes both correlation terms.
VARIANTS = {
    "Baseline": (),
    "Baseline-P": ("propagation",),
    "Baseline-S": ("sample",),
    "Baseline-F": ("feature",),
    "Baseline-D": ("sample", "feature"),
    "Baseline-P-D": ("sample", "feature", "propagation"),
    # Extra controls keep both graph operators and feature noise fixed.
    "TwoView": (),
    "TwoView-P": ("propagation",),
    "TwoView-S-P": ("sample", "propagation"),
    "TwoView-F-P": ("feature", "propagation"),
}
SINGLE_VIEW = frozenset({"Baseline", "Baseline-P"})


@dataclass(frozen=True)
class DCRNConfig:
    """Full-graph fine-tuning settings. Defaults use DBLP's paper schedule."""

    variant: str = "Baseline-P-D"
    epochs: int = 400
    lr: float = 1e-4
    alpha: float = 0.2
    gamma: float = 1e3
    kl_weight: float = 10.0
    kl_mode: str = "mixture"
    adjacency_weight: float = 0.1
    noise_std: float = 0.1
    edge_drop: float = 0.1
    edge_mode: str = "similarity"
    readout_k: int | None = None
    feature_weighting: str = "expanded"
    propagation_mode: str = "fused"
    # Optional branch coefficients for sample AE/IGAE and feature AE/IGAE.
    branch_weights: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError("Unknown DCRN variant")
        if self.epochs < 1 or not isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Expected positive epochs and learning rate")
        if self.readout_k is not None and self.readout_k < 1:
            raise ValueError("Readout size must be positive")
        if not 0 < self.alpha <= 1 or not 0 <= self.edge_drop <= 1:
            raise ValueError("Invalid diffusion or edge masking setting")
        if self.edge_mode not in ("similarity", "random"):
            raise ValueError("Unknown edge masking mode")
        if self.kl_mode not in ("mixture", "branches"):
            raise ValueError("Unknown KL mode")
        if self.feature_weighting not in ("expanded", "balanced"):
            raise ValueError("Unknown feature weighting")
        if self.propagation_mode not in ("fused", "layers"):
            raise ValueError("Unknown propagation mode")
        if self.branch_weights is not None and (
            len(self.branch_weights) != 4
            or any(w < 0 or not isfinite(w) for w in self.branch_weights)
        ):
            raise ValueError("Expected four finite nonnegative branch weights")
        weights = (self.gamma, self.kl_weight, self.adjacency_weight, self.noise_std)
        if any(v < 0 or not isfinite(v) for v in weights):
            raise ValueError("Loss weights and noise must be finite and nonnegative")


def train_dcrn(
    backbone: DFCN,
    features: np.ndarray | sparse.spmatrix,
    adjacency: sparse.csr_matrix,
    *,
    seed: int,
    config: DCRNConfig = DCRNConfig(),
    on_epoch: Callable[[int, dict[str, float]], None] | None = None,
    on_terms: Callable[[int, dict[str, torch.Tensor]], None] | None = None,
) -> TrainingResult:
    """Fine-tune an initialized backbone in place without access to labels.

    Use the same features and raw graph as pretraining, in original node order.
    Centers come from clean joint pretraining. Return the updated backbone,
    clean final embedding and unweighted loss components plus weighted total.
    The optional on_terms observer sees the live graph before each update.

    Each epoch builds two noisy views (equations 1–3), applies the reduction
    terms enabled by config.variant and minimizes equation 12:
    L_REC + lambda L_KL + L_N + L_F + gamma L_R.

    Args:
        backbone: Pretrained DFCN with initialized centers, updated in place.
        features: Node features, dense or sparse, shape (N, d).
        adjacency: Raw binary adjacency without self-loops, shape (N, N).
        seed: Seed for feature noise, random edge masking and the readout order.
        config: Variant, schedule and loss weights.
        on_epoch: Optional callback(epoch, values) after each update.
        on_terms: Optional callback(epoch, terms) before each update.

    Returns:
        TrainingResult with the backbone, the clean final embedding (mean of
        both views for two-view variants), shape (N, k), and the loss history.

    Raises:
        ValueError: If the readout has more groups than nodes.
    """
    device = backbone.centers.device
    x, original = graph_tensors(features, adjacency, device=device)
    groups = config.readout_k or len(backbone.centers)
    if groups > len(x):
        raise ValueError("Readout groups cannot exceed the number of nodes")
    active = VARIANTS[config.variant]
    two_views = config.variant not in SINGLE_VIEW
    model = DCRN(backbone)
    if two_views:
        model.eval()
        with torch.no_grad():
            initial = backbone.encode(x, original).z.cpu().numpy()
        reduced = mask_edges(
            adjacency, initial, config.edge_drop, mode=config.edge_mode, seed=seed
        )
        masked = adjacency_tensor(reduced, device=device)
        diffused = ppr_diffusion(original, config.alpha)
        noise = torch.Generator(device=device).manual_seed(seed)
        order = torch.randperm(
            len(x), generator=torch.Generator().manual_seed(seed)
        ).to(device)
    trace_layers = "propagation" in active and config.propagation_mode == "layers"
    if "propagation" in active and not trace_layers:
        row_adj = adjacency_tensor(adjacency, normalization="row", device=device)

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    history = {k: [] for k in ("total", "reconstruction", "kl", *active)}
    for epoch in range(1, config.epochs + 1):
        terms = {}
        trace = IGAETrace() if trace_layers else None
        if two_views:
            out = model(
                corrupt_features(x, config.noise_std, noise),
                masked,
                corrupt_features(x, config.noise_std, noise),
                diffused,
                original,
                trace=trace,
            )
            combined = out.consensus
            a, b = out.views
            if config.branch_weights is None:
                pairs = [(a.z, b.z, 1.0, 1.0)]
            else:
                sa, sg, fa, fg = config.branch_weights
                pairs = [(a.z_ae, b.z_ae, sa, fa), (a.z_igae, b.z_igae, sg, fg)]
            if "sample" in active:
                terms["sample"] = sum(
                    w * correlation_loss(u, v) for u, v, w, _ in pairs
                )
            if "feature" in active:
                terms["feature"] = sum(
                    w
                    * feature_correlation(
                        u, v, order, groups, weighting=config.feature_weighting
                    )
                    for u, v, _, w in pairs
                )
        else:
            combined = backbone(x, original, trace=trace)
        if "propagation" in active:
            terms["propagation"] = (
                layer_propagation_loss(trace)
                if trace is not None
                else propagation_loss(combined.z, row_adj)
            )
        terms["reconstruction"] = reconstruction_loss(
            combined, x, original, mean=True, adjacency_weight=config.adjacency_weight
        )
        with torch.no_grad():
            target = target_distribution(soft_assignments(combined.z, backbone.centers))
        terms["kl"] = triplet_kl(
            combined, backbone.centers, target, mean=True, mode=config.kl_mode
        )
        # Equations 11–12. Disabled ablation terms contribute exactly zero.
        loss = (
            terms["reconstruction"]
            + config.kl_weight * terms["kl"]
            + terms.get("sample", 0)
            + terms.get("feature", 0)
            + config.gamma * terms.get("propagation", 0)
        )
        if on_terms is not None:
            on_terms(epoch, terms)
        total = _step(loss, optimizer)
        values = {
            "total": total,
            **{name: value.item() for name, value in terms.items()},
        }
        for name, value in values.items():
            history[name].append(value)
        if on_epoch is not None:
            on_epoch(epoch, values)

    # Re-encode after the last update. Retain both structural views, remove noise.
    model.eval()
    with torch.no_grad():
        if two_views:
            a, b = model.encode_views(x, masked, x, diffused)
            z = (a.z + b.z) / 2
        else:
            z = backbone.encode(x, original).z
    return TrainingResult(backbone, z.cpu().numpy(), history)
