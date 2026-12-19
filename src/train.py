"""Label-free DFCN training and reusable pretraining checkpoints."""

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from torch import Tensor
from torch.nn import functional as F

from .data import normalize_adjacency
from .losses import (
    ae_consistency,
    graph_losses,
    reconstruction_loss,
    soft_assignments,
    target_distribution,
    triplet_kl,
)
from .models import DFCN, BackboneOutput


@dataclass(frozen=True)
class TrainConfig:
    """Epoch counts and optimization settings for one fixed DFCN training run."""

    pretrain_epochs: int = 30
    joint_epochs: int = 100
    finetune_epochs: int = 200
    lr: float = 1e-4
    adjacency_weight: float = 0.1
    kl_weight: float = 10.0
    target_interval: int | None = 1
    n_init: int = 20
    mean_losses: bool = False
    batch_size: int | None = None
    unit_guidance: bool = False
    kl_reduction: str | None = None
    independent_adjacency_weight: float | None = None
    joint_adjacency_weight: float | None = None
    unit_init: bool | None = None
    ae_consistency_weight: float = 0.0
    pretrain_lr: float | None = None
    ae_batch_size: int | None = None
    normalization: str = "symmetric"
    kl_mode: str = "mixture"

    @property
    def normalize_initialization(self) -> bool:
        """Inherit guidance geometry for older configs unless explicitly overridden."""
        return self.unit_guidance if self.unit_init is None else self.unit_init

    def __post_init__(self):
        if self.normalization not in ("row", "symmetric"):
            raise ValueError("normalization must be row or symmetric")
        if self.kl_mode not in ("mixture", "branches"):
            raise ValueError("kl_mode must be mixture or branches")
        if self.pretrain_lr is not None and (
            not isfinite(self.pretrain_lr) or self.pretrain_lr <= 0
        ):
            raise ValueError("pretrain_lr must be finite and positive")
        if self.ae_batch_size is not None and self.ae_batch_size < 1:
            raise ValueError("ae_batch_size must be positive or None")
        if self.kl_reduction not in (None, "sum", "batchmean"):
            raise ValueError("kl_reduction must be sum, batchmean or None")
        if (
            self.pretrain_epochs < 0
            or self.joint_epochs < 0
            or self.finetune_epochs < 0
        ):
            raise ValueError("Epoch counts must be nonnegative")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive or None")
        if (
            self.target_interval is not None and self.target_interval < 1
        ) or self.n_init < 1:
            raise ValueError("target_interval and n_init must be positive")
        if not isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        weights = [self.adjacency_weight, self.kl_weight, self.ae_consistency_weight]
        for override in (
            self.independent_adjacency_weight,
            self.joint_adjacency_weight,
        ):
            if override is not None:
                weights.append(override)
        if not all(isfinite(v) and v >= 0 for v in weights):
            raise ValueError("Loss weights must be finite and nonnegative")


def revised_dblp(
    node_count: int, *, node_fusion: bool = True
) -> tuple[TrainConfig, dict]:
    """Return a single-view DBLP schedule and model options for train_dfcn.

    Supply PCA-50 features in fixed graph order. Disable node_fusion to run
    the shared-scalar control with the same encoder sizes and optimizer.

    Args:
        node_count: Number of nodes N, used for node-specific fusion weights.
        node_fusion: Learn per-node fusion weights instead of shared scalars.

    Returns:
        Tuple (config, model_kwargs) for train_dfcn.
    """
    config = TrainConfig(
        pretrain_lr=1e-3,
        ae_batch_size=256,
        normalization="row",
        mean_losses=True,
        kl_mode="branches",
        finetune_epochs=100,
    )
    options = dict(
        ae_hidden=(128, 256, 512),
        ae_negative_slope=0.2,
        graph_hidden=(128, 256),
        graph_activation="tanh_before",
        sigmoid_adjacency=True,
        node_count=node_count if node_fusion else None,
    )
    return config, options


@dataclass
class TrainingResult:
    """Trained network, final node-aligned NumPy embedding and per-stage losses."""

    model: DFCN
    embedding: np.ndarray
    loss_history: dict[str, list[float]]


def graph_tensors(
    features: np.ndarray | sparse.spmatrix,
    adjacency: sparse.spmatrix,
    *,
    device: str = "cpu",
    normalization: str = "symmetric",
) -> tuple[Tensor, Tensor]:
    """Convert X and raw A to float32 features and row or symmetric normalized A.

    Inputs use loader row order. CPU and CUDA keep the graph in sparse COO.
    MPS uses a dense graph because its sparse kernel support is limited.

    Args:
        features: Node features, dense or sparse, shape (N, d).
        adjacency: Raw adjacency without self-loops, shape (N, N).
        device: Torch device name.
        normalization: "symmetric" or "row", both with self-loops.

    Returns:
        Tuple (x, adj) of a dense feature tensor and the normalized adjacency.
    """
    x = features.toarray() if sparse.issparse(features) else np.asarray(features)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite feature matrix")
    if adjacency.shape != (len(x), len(x)):
        raise ValueError("Adjacency shape must match the feature rows")
    adj = adjacency_tensor(adjacency, device=device, normalization=normalization)
    return torch.as_tensor(
        np.ascontiguousarray(x), dtype=torch.float32, device=device
    ), adj


def adjacency_tensor(
    adjacency: sparse.spmatrix, *, device: str = "cpu", normalization: str = "symmetric"
) -> Tensor:
    """Normalize one raw adjacency and move it to the backbone device.

    Args:
        adjacency: Raw adjacency, shape (N, N).
        device: Torch device name.
        normalization: "symmetric" or "row", both with self-loops.

    Returns:
        Normalized adjacency tensor (sparse COO, or dense on MPS).
    """
    a = normalize_adjacency(adjacency, mode=normalization)
    if torch.device(device).type == "mps":
        adj = torch.as_tensor(a.toarray(), device=device)
    else:
        coo = a.tocoo()
        coords = np.stack((coo.row, coo.col))
        adj = (
            torch.sparse_coo_tensor(coords, coo.data, coo.shape, check_invariants=True)
            .coalesce()
            .to(device)
        )
    return adj


def _step(loss: Tensor, optimizer: torch.optim.Optimizer) -> float:
    """Apply a single update, rejecting nonfinite losses and gradient norms."""
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    # Check the norm without clipping finite gradients.
    torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def _embedding(model: DFCN, x: Tensor, adj: Tensor) -> np.ndarray:
    """Return the final fused embedding in node order without loading a decoder."""
    model.eval()
    return model.encode(x, adj).z.cpu().numpy()


def _batches(
    x: Tensor, adj: Tensor, size: int | None, generator: torch.Generator
) -> Iterator[tuple[slice | Tensor, Tensor, Tensor]]:
    """Yield original IDs, features and matching submatrices of normalized A.

    Each node occurs once per epoch. Keep full-graph normalization coefficients
    for retained edges. Cross-batch edges are absent from a minibatch update.
    """
    if size is None or size >= len(x):
        yield slice(None), x, adj
        return
    order = torch.randperm(len(x), generator=generator).to(x.device)
    if adj.layout != torch.strided:
        coo = adj.to_sparse_coo().coalesce()
        rows, cols = coo.indices()
        positions = torch.empty_like(order)
        positions[order] = torch.arange(len(x), device=x.device)
        perm_rows, perm_cols = positions[rows], positions[cols]
    for offset in range(0, len(x), size):
        ids = order[offset : offset + size]
        if adj.layout == torch.strided:
            block = adj[ids[:, None], ids]
        else:
            row, col = perm_rows - offset, perm_cols - offset
            inside = (row >= 0) & (col >= 0) & (row < len(ids)) & (col < len(ids))
            block = x.new_zeros((len(ids), len(ids)))
            block[row[inside], col[inside]] = coo.values()[inside]
        yield ids, x[ids], block


def _reconstruction(
    output: BackboneOutput, x: Tensor, adj: Tensor, config: TrainConfig
) -> Tensor:
    """Apply the same reconstruction settings during pretraining and fine-tuning."""
    return reconstruction_loss(
        output,
        x,
        adj,
        adjacency_weight=config.adjacency_weight,
        mean=config.mean_losses,
    )


def pretrain(
    model: DFCN,
    x: Tensor,
    adj: Tensor,
    config: TrainConfig,
    *,
    seed: int,
    stage_observer: Callable[[str, DFCN, Tensor, Tensor], None] | None = None,
) -> dict[str, list[float]]:
    """Fit each branch, train both decoders from fusion, then initialize centers.

    Operates on dense X and already-normalized adjacency. Mutates the model
    and returns the mean batch loss per epoch for each reconstruction stage.
    An optional observer receives the stage name, model, features and normalized
    graph after each stage. Each optional adjacency weight applies only to
    the named pretraining stage. Fine-tuning retains the original weight.

    Args:
        model: DFCN to pretrain in place.
        x: Dense node features, shape (N, d).
        adj: Normalized adjacency, shape (N, N).
        config: Epoch counts, learning rates and loss settings.
        seed: Seed for shuffling and K-means center initialization.
        stage_observer: Optional callback(stage, model, x, adj) after each stage.

    Returns:
        Dict with per-epoch mean losses under "ae", "igae" and "joint".
    """
    n_clusters = model.centers.shape[0]
    if n_clusters > len(x):
        raise ValueError("Cluster count exceeds the number of nodes")
    model.train()
    generator = torch.Generator().manual_seed(seed)
    history = {"ae": [], "igae": [], "joint": []}
    lr = config.pretrain_lr or config.lr
    ae_opt = torch.optim.Adam(model.ae.parameters(), lr=lr)
    graph_opt = torch.optim.Adam(model.igae.parameters(), lr=lr)
    ae_generator = torch.Generator().manual_seed(seed)
    independent_weight = config.independent_adjacency_weight
    if independent_weight is None:
        independent_weight = config.adjacency_weight
    for _ in range(config.pretrain_epochs):
        ae_losses, graph_losses_epoch = [], []
        for _, xb, ab in _batches(x, adj, config.batch_size, generator):
            # Only the standalone AE may subdivide a graph batch. All graph
            # stages retain their original neighborhoods and node numbering.
            ae_batches = (xb,)
            if config.ae_batch_size and config.ae_batch_size < len(xb):
                order = torch.randperm(len(xb), generator=ae_generator).to(xb.device)
                ae_batches = xb[order].split(config.ae_batch_size)
            for features in ae_batches:
                _, x_hat = model.ae(features)
                ae_losses.append(_step(F.mse_loss(x_hat, features), ae_opt))
            z, z_hat = model.igae(xb, ab)
            weighted, structure = graph_losses(
                z,
                z_hat,
                xb,
                ab,
                mean=config.mean_losses,
                sigmoid=model.sigmoid_adjacency,
                block_size=model.fusion.block_size,
            )
            loss = weighted + independent_weight * structure
            graph_losses_epoch.append(_step(loss, graph_opt))
        history["ae"].append(float(np.mean(ae_losses)))
        history["igae"].append(float(np.mean(graph_losses_epoch)))

    if stage_observer is not None:
        with torch.no_grad():
            stage_observer("independent", model, x, adj)
    if config.joint_adjacency_weight is not None:
        config = replace(config, adjacency_weight=config.joint_adjacency_weight)
    joint_opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(config.joint_epochs):
        losses = []
        for ids, xb, ab in _batches(x, adj, config.batch_size, generator):
            loss = _reconstruction(model(xb, ab, node_ids=ids), xb, ab, config)
            losses.append(_step(loss, joint_opt))
        history["joint"].append(float(np.mean(losses)))

    initialize_centers(model, x, adj, config, seed=seed)
    if stage_observer is not None:
        with torch.no_grad():
            stage_observer("joint", model, x, adj)
    return history


@torch.no_grad()
def initialize_centers(
    model: DFCN, x: Tensor, adj: Tensor, config: TrainConfig, *, seed: int
) -> None:
    """Fit centers to raw or row-normalized fused vectors independently of guidance.

    Args:
        model: DFCN whose centers are overwritten in place.
        x: Dense node features, shape (N, d).
        adj: Normalized adjacency, shape (N, N).
        config: Supplies n_init and whether to normalize embeddings first.
        seed: K-means random state.

    Returns:
        None. model.centers holds the K-means centers, shape (C, k).
    """
    z = _embedding(model, x, adj)
    if config.normalize_initialization:
        z = normalize(z)
    n_clusters = model.centers.size(0)
    init = KMeans(n_clusters=n_clusters, n_init=config.n_init, random_state=seed)
    init.fit(z)
    model.centers.copy_(torch.as_tensor(init.cluster_centers_))


def fine_tune(
    model: DFCN,
    x: Tensor,
    adj: Tensor,
    config: TrainConfig,
    *,
    seed: int,
    probe: Callable[[int, Tensor, Tensor], None] | None = None,
    on_target: Callable[[int, Tensor], None] | None = None,
) -> dict[str, list[float]]:
    """Optimize pretrained DFCN, refreshing frozen targets every T epochs.

    Compute targets over all nodes to retain global cluster frequencies.
    Return epoch means of total loss and the unweighted terms. With positive
    ae_consistency_weight, preserve the initial attribute directions using
    the same node reduction as KL. This reference never refreshes. An optional
    probe sees the zero-based epoch and first batch's reconstruction and
    weighted KL before the update. It must preserve the computation graph.
    on_target receives the zero-based epoch and a read-only full target at
    each construction. A None interval freezes the initial target.

    Args:
        model: Pretrained DFCN, updated in place.
        x: Dense node features, shape (N, d).
        adj: Normalized adjacency, shape (N, N).
        config: Fine-tuning epochs, learning rate and loss weights.
        seed: Seed for minibatch order.
        probe: Optional callback(epoch, reconstruction, weighted_kl).
        on_target: Optional callback(epoch, target) at each target refresh.

    Returns:
        Dict of per-epoch means under "finetune" (weighted total),
        "reconstruction", "kl" and, when enabled, "ae_consistency".
    """
    model.train()
    generator = torch.Generator().manual_seed(seed + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    history = {"finetune": [], "reconstruction": [], "kl": []}
    reference = None
    if config.ae_consistency_weight and config.finetune_epochs:
        with torch.no_grad():
            reference = F.normalize(model.ae.encoder(x), dim=1)
        history["ae_consistency"] = []
    mean_kl = (
        config.mean_losses
        if config.kl_reduction is None
        else config.kl_reduction == "batchmean"
    )
    target = None
    for epoch in range(config.finetune_epochs):
        refresh = epoch == 0 or (
            config.target_interval is not None and epoch % config.target_interval == 0
        )
        losses = []
        for ids, xb, ab in _batches(x, adj, config.batch_size, generator):
            output = model(xb, ab, node_ids=ids)
            if refresh and config.kl_weight:
                # Refresh once before the first optimizer step of this epoch.
                with torch.no_grad():
                    z = output.z if len(xb) == len(x) else model.encode(x, adj).z
                    target = target_distribution(
                        soft_assignments(
                            z, model.centers, unit_vectors=config.unit_guidance
                        )
                    )
                    if on_target is not None:
                        on_target(epoch, target)
                refresh = False
            rec = _reconstruction(output, xb, ab, config)
            kl = rec.new_zeros(())
            if config.kl_weight:
                assert target is not None
                kl = triplet_kl(
                    output,
                    model.centers,
                    target[ids],
                    mean=mean_kl,
                    unit_vectors=config.unit_guidance,
                    mode=config.kl_mode,
                )
            weighted_kl = config.kl_weight * kl
            if probe is not None and not losses:
                probe(epoch, rec, weighted_kl)
            objective = rec + weighted_kl
            terms = [rec.item(), kl.item()]
            if reference is not None:
                penalty = ae_consistency(output.z_ae, reference[ids], mean=mean_kl)
                objective = objective + config.ae_consistency_weight * penalty
                terms.append(penalty.item())
            losses.append((_step(objective, optimizer), *terms))
        for key, value in zip(history, np.mean(losses, axis=0), strict=True):
            history[key].append(float(value))
    return history


def train_dfcn(
    features: np.ndarray | sparse.spmatrix,
    adjacency: sparse.spmatrix,
    n_clusters: int,
    *,
    seed: int,
    config: TrainConfig = TrainConfig(),
    device: str = "cpu",
    model_kwargs: dict | None = None,
    pretrained_path: Path | None = None,
    stage_observer: Callable[[str, DFCN, Tensor, Tensor], None] | None = None,
) -> TrainingResult:
    """Train from raw graph inputs with no class labels or evaluation feedback.

    model_kwargs overrides DFCN widths and attention block size. If supplied,
    pretrained_path receives a checkpoint after center initialization and
    before fine-tuning. The optional read-only stage_observer sees each completed
    stage as in pretrain. Return the model, embedding and stage histories.

    Args:
        features: Node features, dense or sparse, shape (N, d).
        adjacency: Raw adjacency without self-loops, shape (N, N).
        n_clusters: Number of clusters C.
        seed: Seed for initialization, shuffling and K-means.
        config: Training schedule; finetune_epochs=0 stops after pretraining.
        device: Torch device name.
        model_kwargs: Optional DFCN constructor overrides.
        pretrained_path: Where to save the checkpoint after pretraining.
        stage_observer: Optional callback after each pretraining stage.

    Returns:
        TrainingResult with the model, final fused embedding (N, k) and the
        loss history of every stage.
    """
    x, adj = graph_tensors(
        features, adjacency, device=device, normalization=config.normalization
    )
    if (model_kwargs or {}).get("node_count") not in (None, len(x)):
        raise ValueError("node_count must match the full graph")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = DFCN(x.size(1), n_clusters, **(model_kwargs or {})).to(device)
    history = pretrain(model, x, adj, config, seed=seed, stage_observer=stage_observer)
    if pretrained_path is not None:
        path = Path(pretrained_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_kwargs": model.architecture,
                "state_dict": model.state_dict(),
                "seed": seed,
                "config": asdict(config),
                "history": history,
            },
            path,
        )
    history.update(fine_tune(model, x, adj, config, seed=seed))
    if stage_observer is not None and config.finetune_epochs:
        with torch.no_grad():
            stage_observer("finetune", model, x, adj)
    return TrainingResult(model, _embedding(model, x, adj), history)


def load_pretrained(path: Path, *, device: str = "cpu") -> DFCN:
    """Restore the fusion backbone and initialized centers before fine-tuning.

    Args:
        path: Checkpoint written by train_dfcn.
        device: Torch device for the restored model.

    Returns:
        DFCN in eval mode with pretrained weights and initialized centers.
    """
    saved = torch.load(path, weights_only=True, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        model = DFCN(**saved["model_kwargs"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()
