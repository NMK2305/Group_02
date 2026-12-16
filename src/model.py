"""Main implementation of DCRN (Liu et al., AAAI 2022) from the paper's description.

Sections:
    1. Network: AE, IGAE and the siamese DCRN encoder (DFCN backbone).
    2. Objectives: L_N, L_F (Eq. 4-8), L_R (Eq. 10), L_REC and L_KL (Eq. 12).
    3. Training: pretraining and Algorithm 1, plus cached multi-seed runs.
"""

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from . import utils
from .data import load_dataset, normalize_adjacency
from .metrics import METRICS, evaluate


# =============================================================================
# 1. Network
# =============================================================================

class AE(nn.Module):
    """MLP autoencoder D -> 128 -> 256 -> 512 -> d -> 512 -> 256 -> 128 -> D."""

    def __init__(self, n_input: int, n_z: int = 20, dims: tuple = (128, 256, 512)):
        """
        Args:
            n_input: attribute dimension D.
            n_z: embedding dimension d.
            dims: hidden encoder widths; the decoder mirrors them.
        """
        super().__init__()
        enc = [n_input, *dims, n_z]
        dec = [n_z, *reversed(dims), n_input]
        self.enc = nn.ModuleList(nn.Linear(a, b) for a, b in zip(enc[:-1], enc[1:]))
        self.dec = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dec[:-1], dec[1:]))

    @staticmethod
    def _run(layers: nn.ModuleList, h: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(layers):
            h = layer(h)
            if i < len(layers) - 1:
                h = F.leaky_relu(h, 0.2)
        return h

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return Z_ae (N, d) for attributes x (N, D)."""
        return self._run(self.enc, x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Return the reconstructed attributes (N, D) for z (N, d)."""
        return self._run(self.dec, z)


class GCNLayer(nn.Module):
    """IGAE layer H' = Â · act(H W) with an optional tanh activation."""

    def __init__(self, n_in: int, n_out: int, activate: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_in, n_out))
        nn.init.xavier_uniform_(self.weight)
        self.activate = activate

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Propagate h (N, n_in) over a dense or sparse normalized adjacency (N, N)."""
        h = h @ self.weight
        if self.activate:
            h = torch.tanh(h)
        return adj @ h


class IGAE(nn.Module):
    """Improved graph autoencoder reconstructing attributes and structure."""

    def __init__(self, n_input: int, n_z: int = 20, dims: tuple = (128, 256)):
        """
        Args:
            n_input: attribute dimension D.
            n_z: embedding dimension d.
            dims: hidden encoder widths; the decoder mirrors them.
        """
        super().__init__()
        enc = [n_input, *dims, n_z]
        dec = [n_z, *reversed(dims), n_input]
        last = len(enc) - 2
        self.enc = nn.ModuleList(
            GCNLayer(a, b, activate=i < last) for i, (a, b) in enumerate(zip(enc[:-1], enc[1:]))
        )
        self.dec = nn.ModuleList(GCNLayer(a, b) for a, b in zip(dec[:-1], dec[1:]))

    def encode(self, x: torch.Tensor, adj: torch.Tensor, layers: bool = False):
        """Return Z_igae (N, d), and the list of every layer output if layers is True."""
        outs = []
        for layer in self.enc:
            x = layer(x, adj)
            outs.append(x)
        return (x, outs) if layers else x

    def decode(self, z: torch.Tensor, adj: torch.Tensor, layers: bool = False):
        """Return reconstructed attributes (N, D), and every layer output if layers is True.

        The structure reconstruction sigmoid(ZZᵀ) + sigmoid(X̂X̂ᵀ) is evaluated
        lazily in `structure_loss` so large graphs can subsample it.
        """
        h, outs = z, []
        for layer in self.dec:
            h = layer(h, adj)
            outs.append(h)
        return (h, outs) if layers else h


class DCRN(nn.Module):
    """Siamese encoder, embedding fusion (Eq. 9) and clustering head of DCRN.

    For each view v: Z_i = a·Z_ae + (1 − a)·Z_igae, Z_l = Â_v Z_i,
    Z_g = softmax(Z_l Z_lᵀ) Z_l and Z^v = β·Z_g + Z_l. The clustering embedding
    is Z = mean over views of Z^v.
    """

    def __init__(self, n_input: int, n_clusters: int, n_z: int = 20):
        """
        Args:
            n_input: attribute dimension D.
            n_clusters: number of clusters C.
            n_z: embedding dimension d.
        """
        super().__init__()
        self.ae = AE(n_input, n_z)
        self.igae = IGAE(n_input, n_z)
        self.a = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.zeros(1))
        self.centers = nn.Parameter(torch.zeros(n_clusters, n_z))

    def encode_view(self, x: torch.Tensor, adj: torch.Tensor) -> dict:
        """Encode one view.

        Args:
            x: (possibly corrupted) attributes (N, D).
            adj: normalized adjacency of the view, dense or sparse (N, N).

        Returns:
            Dict with z_ae, z_igae and the fused view embedding z.
        """
        z_ae = self.ae.encode(x)
        z_igae, layers = self.igae.encode(x, adj, layers=True)
        z_l = adj @ (self.a * z_ae + (1.0 - self.a) * z_igae)
        z_g = torch.softmax(z_l @ z_l.T, dim=1) @ z_l
        return {"z_ae": z_ae, "z_igae": z_igae, "z": self.beta * z_g + z_l,
                "layers": layers, "adj": adj}

    def soft_assign(self, z: torch.Tensor, dof: float = 1.0) -> torch.Tensor:
        """Student-t soft assignment Q (N, C) to the cluster centers."""
        q = (1.0 + torch.cdist(z, self.centers).pow(2) / dof).pow(-(dof + 1.0) / 2.0)
        return q / q.sum(1, keepdim=True)

    def forward(self, views: list, adj_rec: torch.Tensor) -> dict:
        """Run the network on one or two views.

        Args:
            views: list of (attributes, normalized adjacency) pairs.
            adj_rec: normalized original adjacency used by the IGAE decoder.

        Returns:
            Dict with z_views, z, z_ae, z_igae (view means), x_hat_ae, x_hat_igae
            and the soft assignments q, q_ae, q_igae.
        """
        outs = [self.encode_view(x, a) for x, a in views]

        def mean(key):
            return torch.stack([o[key] for o in outs]).mean(0)

        z, z_ae, z_igae = mean("z"), mean("z_ae"), mean("z_igae")
        x_hat_igae, dec_layers = self.igae.decode(z, adj_rec, layers=True)
        return {
            "views": outs,
            "dec_layers": dec_layers,
            "adj_rec": adj_rec,
            "z_views": [o["z"] for o in outs],
            "z": z,
            "z_ae": z_ae,
            "z_igae": z_igae,
            "x_hat_ae": self.ae.decode(z),
            "x_hat_igae": x_hat_igae,
            "q": self.soft_assign(z),
            "q_ae": self.soft_assign(z_ae),
            "q_igae": self.soft_assign(z_igae),
        }


# =============================================================================
# 2. Objectives
# =============================================================================

def correlation_to_identity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance between the cross cosine matrix of a, b and I.

    Eq. 5 and 8 average (S − I)² over all M² entries, which gives the diagonal
    (same node in both views) a weight of only 1/M and drives every cosine,
    positives included, towards 0. Like the authors' code, we average the
    diagonal and off-diagonal terms separately and add them.

    Args:
        a, b: matrices (M, k); row i of a and row j of b give S_ij = cos(a_i, b_j).

    Returns:
        Scalar mean_i (S_ii − 1)² + mean_{i≠j} S_ij².
    """
    s = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T
    m = s.shape[0]
    diag = s.diagonal()
    off_sq = s.pow(2).sum() - diag.pow(2).sum()
    return (diag - 1.0).pow(2).mean() + off_sq / max(m * (m - 1), 1)


def scr_loss(z1: torch.Tensor, z2: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
    """Sample-level correlation reduction L_N (Eq. 4-5).

    Args:
        z1, z2: view embeddings (N, d).
        index: optional node subset; the full N × N matrix is used when None.
            Subsampling is our addition for graphs too large for GPU memory.

    Returns:
        Scalar L_N.
    """
    if index is not None:
        z1, z2 = z1[index], z2[index]
    return correlation_to_identity(z1, z2)


def readout(z: torch.Tensor, k: int, perm: torch.Tensor | None = None) -> torch.Tensor:
    """Readout R: R^{d×N} -> R^{d×K} (Eq. 6).

    Following Figure 3, nodes are split into K groups of about N/K nodes and
    averaged. The paper does not state how groups are formed; we use a fixed
    random permutation so the result does not depend on file order.

    Args:
        z: embedding (N, d).
        k: number of groups K (the paper sets K = C).
        perm: optional node permutation (N,).

    Returns:
        Cluster-level embedding Z̃ (d, K).
    """
    if perm is not None:
        z = z[perm]
    return torch.stack([g.mean(0) for g in torch.tensor_split(z, k, dim=0)], dim=1)


def fcr_loss(z1: torch.Tensor, z2: torch.Tensor, k: int, perm: torch.Tensor | None = None) -> torch.Tensor:
    """Feature-level correlation reduction L_F (Eq. 7-8) on readout embeddings.

    Returns:
        Scalar (1/d²) Σ (S^F − I)² with S^F (d, d).
    """
    return correlation_to_identity(readout(z1, k, perm), readout(z2, k, perm))


def jsd(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Mean row-wise Jensen-Shannon divergence between softmax(p) and softmax(q)."""
    p, q = torch.softmax(p_logits, 1), torch.softmax(q_logits, 1)
    log_m = (0.5 * (p + q)).clamp_min(1e-12).log()
    kl_p = (p * (p.clamp_min(1e-12).log() - log_m)).sum(1)
    kl_q = (q * (q.clamp_min(1e-12).log() - log_m)).sum(1)
    return 0.5 * (kl_p + kl_q).mean()


def propagation_regularization(z: torch.Tensor, adj_row: torch.Tensor) -> torch.Tensor:
    """Propagated regularization L_R = JSD(Z, ÃZ) with Ã = D^{-1}(A + I) (Eq. 10)."""
    return jsd(z, adj_row @ z)


def layer_propagation_regularization(out: dict) -> torch.Tensor:
    """L_R on every IGAE layer, as in the authors' code.

    Eq. 10 writes L_R on the fused embedding Z. With γ = 1e3 that term can be
    driven to 0 by rows with equal entries (a uniform softmax), which collapses
    Z. The authors' code instead sums, over the three encoder layers (averaged
    over the views) and the three decoder layers, JSD(H, ÂH) where Â is the
    adjacency the layer propagates with.
    """
    views = out["views"]
    loss = 0.0
    for i in range(len(views[0]["layers"])):
        h = torch.stack([v["layers"][i] for v in views]).mean(0)
        ah = torch.stack([v["adj"] @ v["layers"][i] for v in views]).mean(0)
        loss = loss + jsd(h, ah)
    for h in out["dec_layers"]:
        loss = loss + jsd(h, out["adj_rec"] @ h)
    return loss


# Weights of L_N and L_F on the AE and IGAE branches in the authors' code
# (not in the paper): (L_N AE, L_N IGAE, L_F AE, L_F IGAE).
DICR_WEIGHTS = {"dblp": (0.01, 10.0, 0.5, 0.5), "acm": (0.01, 10.0, 0.5, 0.5)}
DEFAULT_DICR_WEIGHTS = (0.1, 5.0, 1.0, 1.0)


def structure_loss(
    z: torch.Tensor, x_hat: torch.Tensor, adj_norm: torch.Tensor, index: torch.Tensor | None = None
) -> torch.Tensor:
    """IGAE structure reconstruction MSE between sigmoid(ZZᵀ) + sigmoid(X̂X̂ᵀ) and Â.

    Args:
        z: fused embedding (N, d).
        x_hat: IGAE attribute reconstruction (N, D).
        adj_norm: symmetric normalized adjacency, sparse or dense (N, N).
        index: optional node subset for large graphs.

    Returns:
        Scalar MSE over the (sub)matrix.
    """
    if index is not None:
        z, x_hat = z[index], x_hat[index]
        target = adj_norm.index_select(0, index).index_select(1, index)
    else:
        target = adj_norm
    target = target.to_dense() if target.is_sparse else target
    a_hat = torch.sigmoid(z @ z.T) + torch.sigmoid(x_hat @ x_hat.T)
    return F.mse_loss(a_hat, target)


def reconstruction_loss(
    out: dict,
    x: torch.Tensor,
    adj_x: torch.Tensor,
    adj_norm: torch.Tensor,
    structure_weight: float = 0.1,
    index: torch.Tensor | None = None,
) -> torch.Tensor:
    """L_REC of DFCN: AE and IGAE attribute MSE plus weighted structure MSE.

    Args:
        out: output of DCRN.forward.
        x: original attributes (N, D).
        adj_x: precomputed Â X, the IGAE attribute target.
        adj_norm: symmetric normalized adjacency.
        structure_weight: weight of the structure term.
        index: optional node subset for the structure term.

    Returns:
        Scalar L_REC.
    """
    return (
        F.mse_loss(out["x_hat_ae"], x)
        + F.mse_loss(out["x_hat_igae"], adj_x)
        + structure_weight * structure_loss(out["z"], out["x_hat_igae"], adj_norm, index)
    )


def target_distribution(q: torch.Tensor) -> torch.Tensor:
    """Target P_ij ∝ q_ij² / Σ_i q_ij, normalized per row."""
    w = q.pow(2) / q.sum(0)
    return w / w.sum(1, keepdim=True)


def clustering_loss(out: dict) -> torch.Tensor:
    """L_KL = KL(P ‖ (Q + Q_ae + Q_igae) / 3) with P computed from detached Q."""
    p = target_distribution(out["q"].detach())
    mix = (out["q"] + out["q_ae"] + out["q_igae"]) / 3.0
    return F.kl_div(mix.clamp_min(1e-12).log(), p, reduction="batchmean")


# =============================================================================
# 3. Training
# =============================================================================

PROJECT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("DCRN_RESULTS", PROJECT / "results" / "runs"))
CHECKPOINT_DIR = Path(os.environ.get("DCRN_CHECKPOINTS", PROJECT / "checkpoints"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parameters Setting section of the paper.
PAPER_LR = {"amap": 1e-3, "dblp": 1e-4, "acm": 5e-5, "cite": 1e-5, "pubmed": 1e-5, "corafull": 1e-5}
PAPER_ALPHA = {"pubmed": 0.1}


@dataclass(frozen=True)
class Config:
    """One training run. The use_* flags switch DCRN components for ablations.

    Attributes:
        use_scr: sample-level correlation reduction L_N.
        use_fcr: feature-level correlation reduction L_F.
        use_prop: propagated regularization γ·L_R.
        view_mode: "paper" for (X̃, A^m) and (X̃, A^d); "single" for one
            undistorted view (X, Â) as in the DFCN baseline; "same" for two
            feature-corrupted views sharing Â.
        edge_mode: "similarity" (paper) or "random" edge removal for A^m.
        lr, alpha: None selects the paper value for the dataset.
        resample_noise: draw new feature noise every epoch instead of once.
        node_sample: if set, L_N and the structure term use this many random
            nodes per epoch (memory saving for PUBMED and CORAFULL).
        dicr_on: "branches" applies L_N and L_F to the AE and IGAE view
            embeddings with the authors' weights; "fused" applies them to the
            fused view embeddings of Eq. 4 and 7.
        prop_on: "layers" applies L_R to every IGAE layer as in the authors'
            code; "fused" applies Eq. 10 to the fused embedding Z.
    """

    dataset: str = "dblp"
    seed: int = 0
    use_scr: bool = True
    use_fcr: bool = True
    use_prop: bool = True
    view_mode: str = "paper"
    edge_mode: str = "similarity"
    pretrain: bool = True
    lr: float | None = None
    alpha: float | None = None
    epochs: int = 400
    lambda_kl: float = 10.0
    gamma: float = 1e3
    edge_drop: float = 0.1
    noise_std: float = 0.1
    resample_noise: bool = True
    n_z: int = 20
    readout_k: int | None = None
    dicr_on: str = "branches"
    prop_on: str = "layers"
    node_sample: int | None = None
    ae_epochs: int = 30
    igae_epochs: int = 30
    joint_epochs: int = 100
    pretrain_lr: float = 1e-3
    eval_every: int = 10

    def resolved(self) -> "Config":
        """Return a copy with paper defaults filled in for lr and alpha."""
        return replace(
            self,
            dataset=self.dataset.lower(),
            lr=PAPER_LR.get(self.dataset.lower(), 1e-4) if self.lr is None else self.lr,
            alpha=PAPER_ALPHA.get(self.dataset.lower(), 0.2) if self.alpha is None else self.alpha,
        )

    def key(self) -> str:
        """Short hash identifying the resolved configuration (the cache key)."""
        text = json.dumps(asdict(self.resolved()), sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:16]


def kmeans_eval(z: torch.Tensor, y: np.ndarray, k: int, seed: int) -> tuple:
    """Cluster an embedding with K-means and score it.

    Returns:
        (metrics dict, cluster centers as an array (k, d)).
    """
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(z.detach().cpu().numpy())
    return evaluate(y, km.labels_), km.cluster_centers_


def pretrain(model: DCRN, x: torch.Tensor, adj: torch.Tensor, cfg: Config) -> None:
    """Pretrain as in the paper: AE and IGAE separately with L_REC, then jointly.

    Args:
        model: freshly initialized DCRN, updated in place.
        x: attributes (N, D).
        adj: symmetric normalized adjacency (sparse).
        cfg: uses ae_epochs, igae_epochs, joint_epochs, pretrain_lr, node_sample, seed.
    """
    gen = torch.Generator().manual_seed(cfg.seed)
    mse = torch.nn.functional.mse_loss
    opt = torch.optim.Adam(model.ae.parameters(), lr=cfg.pretrain_lr)
    for _ in range(cfg.ae_epochs):
        for idx in torch.randperm(x.shape[0], generator=gen).to(x.device).split(256):
            loss = mse(model.ae.decode(model.ae.encode(x[idx])), x[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    adj_x = adj @ x
    opt = torch.optim.Adam(model.igae.parameters(), lr=cfg.pretrain_lr)
    for _ in range(cfg.igae_epochs):
        idx = _sample(x.shape[0], cfg.node_sample, gen, x.device)
        z = model.igae.encode(x, adj)
        x_hat = model.igae.decode(z, adj)
        loss = mse(x_hat, adj_x) + 0.1 * structure_loss(z, x_hat, adj, idx)
        opt.zero_grad()
        loss.backward()
        opt.step()

    params = [p for name, p in model.named_parameters() if name != "centers"]
    opt = torch.optim.Adam(params, lr=cfg.pretrain_lr)
    for _ in range(cfg.joint_epochs):
        idx = _sample(x.shape[0], cfg.node_sample, gen, x.device)
        out = model([(x, adj)], adj)
        loss = reconstruction_loss(out, x, adj_x, adj, index=idx)
        opt.zero_grad()
        loss.backward()
        opt.step()


def _sample(n: int, size: int | None, gen: torch.Generator, device) -> torch.Tensor | None:
    """Random node subset of the given size, or None to use every node."""
    if size is None or size >= n:
        return None
    return torch.randperm(n, generator=gen)[:size].to(device)


def _load_model(n_input: int, n_clusters: int, x, adj, cfg: Config) -> DCRN:
    """Build DCRN and load or create pretrained weights cached per dataset and seed."""
    utils.set_seed(cfg.seed)
    model = DCRN(n_input, n_clusters, cfg.n_z).to(DEVICE)
    if not cfg.pretrain:
        return model
    tag = (
        f"{cfg.dataset}_s{cfg.seed}_z{cfg.n_z}_{cfg.ae_epochs}-{cfg.igae_epochs}-"
        f"{cfg.joint_epochs}_lr{cfg.pretrain_lr}_ns{cfg.node_sample}"
    )
    path = CHECKPOINT_DIR / "pretrain" / f"{tag}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
    else:
        pretrain(model, x, adj, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
    return model


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train(cfg: Config, verbose: bool = False, log=None) -> dict:
    """Run Algorithm 1 for one configuration.

    Args:
        cfg: run configuration.
        verbose: print metrics at each evaluation.
        log: optional callable(dict) receiving per-evaluation metrics (e.g. wandb.log).

    Returns:
        Dict with "final" (K-means on Z after the last epoch, the reported
        result), "best" (evaluation with the highest ACC, which peeks at the
        labels and is kept only to compare with the authors' code), "history",
        "time" in seconds, "config", "dataset_version" and "commit".
    """
    cfg = cfg.resolved()
    start = time.time()
    data = load_dataset(cfg.dataset)
    y = data.labels
    k = int(y.max() + 1)
    x = torch.from_numpy(data.features.toarray().astype(np.float32)).to(DEVICE)
    a_sym = normalize_adjacency(data.adjacency, mode="symmetric")
    adj = utils.to_torch_sparse(a_sym, DEVICE)
    adj_row = utils.to_torch_sparse(normalize_adjacency(data.adjacency), DEVICE)
    adj_x = adj @ x

    model = _load_model(x.shape[1], k, x, adj, cfg)
    utils.set_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    # Graph distortion module.
    if cfg.view_mode == "single":
        structures = [adj]
    elif cfg.view_mode == "same":
        structures = [adj, adj]
    elif cfg.view_mode == "paper":
        with torch.no_grad():
            z0 = model.encode_view(x, adj)["z"].cpu().numpy()
        a_m = utils.remove_edges(data.adjacency, cfg.edge_drop, mode=cfg.edge_mode, embedding=z0, seed=cfg.seed)
        structures = [
            utils.to_torch_sparse(normalize_adjacency(a_m, mode="symmetric"), DEVICE),
            utils.ppr_diffusion(a_sym, cfg.alpha, DEVICE),
        ]
    else:
        raise ValueError(f"unknown view_mode {cfg.view_mode!r}")

    def make_views():
        if len(structures) == 1:
            return [(x, structures[0])]
        return [(utils.corrupt_features(x, cfg.noise_std, gen), s) for s in structures]

    views = make_views()
    with torch.no_grad():
        z = model(views, adj)["z"]
    metrics0, centers = kmeans_eval(z, y, k, cfg.seed)
    model.centers.data = torch.tensor(centers, dtype=torch.float32, device=DEVICE)

    readout_k = cfg.readout_k or k
    perm = torch.randperm(x.shape[0], generator=gen).to(DEVICE)
    two_views = len(structures) == 2
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history = [{"epoch": 0, **metrics0}]

    for epoch in range(1, cfg.epochs + 1):
        if cfg.resample_noise and two_views:
            views = make_views()
        idx = _sample(x.shape[0], cfg.node_sample, gen, DEVICE)
        out = model(views, adj)
        loss = reconstruction_loss(out, x, adj_x, adj, index=idx)
        loss = loss + cfg.lambda_kl * clustering_loss(out)
        if two_views and cfg.dicr_on == "branches":
            w_nae, w_nig, w_fae, w_fig = DICR_WEIGHTS.get(cfg.dataset, DEFAULT_DICR_WEIGHTS)
            v1, v2 = out["views"]
            if cfg.use_scr:
                loss = loss + w_nae * scr_loss(v1["z_ae"], v2["z_ae"], index=idx)
                loss = loss + w_nig * scr_loss(v1["z_igae"], v2["z_igae"], index=idx)
            if cfg.use_fcr:
                loss = loss + w_fae * fcr_loss(v1["z_ae"], v2["z_ae"], readout_k, perm)
                loss = loss + w_fig * fcr_loss(v1["z_igae"], v2["z_igae"], readout_k, perm)
        elif two_views:
            if cfg.use_scr:
                loss = loss + scr_loss(*out["z_views"], index=idx)
            if cfg.use_fcr:
                loss = loss + fcr_loss(*out["z_views"], readout_k, perm)
        if cfg.use_prop:
            if cfg.prop_on == "layers":
                loss = loss + cfg.gamma * layer_propagation_regularization(out)
            else:
                loss = loss + cfg.gamma * propagation_regularization(out["z"], adj_row)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            m, _ = kmeans_eval(out["z"], y, k, cfg.seed)
            row = {"epoch": epoch, "loss": loss.item(), **m}
            history.append(row)
            if log:
                log(row)
            if verbose:
                print(epoch, {key: round(v, 2) for key, v in m.items()})

    best = max(history, key=lambda r: r["ACC"])
    return {
        "config": asdict(cfg),
        "final": {m: history[-1][m] for m in METRICS},
        "best": {m: best[m] for m in METRICS},
        "history": history,
        "time": time.time() - start,
        "dataset_version": data.spec.sha256[:12],
        "commit": _git_commit(),
        "device": str(DEVICE),
    }


def run_many(configs: list, cache_name: str, verbose: bool = True, wandb_project: str | None = None) -> list:
    """Run configurations, reusing results stored in a JSON cache.

    Args:
        configs: list of Config.
        cache_name: JSON file name under RESULTS_DIR (shared between notebooks).
        verbose: print progress.
        wandb_project: if set, log each new run to this Weights & Biases project.

    Returns:
        Results in the order of configs (see `train`).
    """
    path = RESULTS_DIR / cache_name
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results = []
    for i, cfg in enumerate(configs):
        key = cfg.key()
        if key not in cache:
            if verbose:
                print(f"[{i + 1}/{len(configs)}] {cfg}")
            run = None
            if wandb_project:
                import wandb

                run = wandb.init(project=wandb_project, config=asdict(cfg.resolved()), reinit=True)
            cache[key] = train(cfg, log=run.log if run else None)
            if run:
                run.summary.update({f"final/{m}": v for m, v in cache[key]["final"].items()})
                run.finish()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache), encoding="utf-8")
        results.append(cache[key])
    return results
