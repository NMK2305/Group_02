"""Supporting utilities for DCRN experiments.

Sections:
    1. Reproducibility and graph distortion (paper Eq. 1-3).
    2. Experiment variants and per-dataset budgets used by the notebooks.
    3. Published values, comparison tables with relative error, and plots.
"""

import math
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .metrics import METRICS, summarize


# =============================================================================
# 1. Reproducibility and graph distortion
# =============================================================================

def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_torch_sparse(matrix: sparse.spmatrix, device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert a SciPy sparse matrix to a coalesced float32 torch COO tensor.

    Args:
        matrix: any SciPy sparse matrix.
        device: target device.

    Returns:
        Sparse tensor with the same shape and values.
    """
    coo = sparse.coo_matrix(matrix, dtype=np.float32)
    index = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data)
    return torch.sparse_coo_tensor(index, values, coo.shape, device=device, check_invariants=False).coalesce()


def corrupt_features(
    x: torch.Tensor, std: float = 0.1, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Feature corruption X̃ = X ⊙ N with N ~ N(1, std) (Eq. 1).

    Args:
        x: dense attribute matrix (N, D).
        std: noise standard deviation; the paper writes N(1, 0.1).
        generator: CPU generator for reproducibility.

    Returns:
        Corrupted attributes with the shape and device of x.
    """
    noise = torch.randn(x.shape, generator=generator) * std + 1.0
    return x * noise.to(x.device)


def remove_edges(
    adjacency: sparse.csr_matrix,
    rate: float = 0.1,
    *,
    mode: str = "similarity",
    embedding: np.ndarray | None = None,
    seed: int = 0,
) -> sparse.csr_matrix:
    """Edge perturbation: drop a fraction of undirected edges.

    With mode "similarity" (the paper), drop the edges whose endpoints have the
    lowest cosine similarity in latent space. With mode "random" (our ablation),
    drop a uniformly random subset of the same size.

    Args:
        adjacency: binary symmetric loop-free CSR adjacency.
        rate: fraction of undirected edges to drop (the paper uses 0.1).
        mode: "similarity" or "random".
        embedding: node embedding (N, d), required for "similarity".
        seed: random seed for "random".

    Returns:
        Symmetric binary CSR adjacency A ⊙ M, still without self-loops.
    """
    upper = sparse.triu(adjacency, k=1).tocoo()
    rows, cols = upper.row, upper.col
    n_drop = int(round(rate * len(rows)))
    if mode == "similarity":
        if embedding is None:
            raise ValueError("similarity mode needs an embedding")
        z = embedding / (np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-12)
        scores = np.einsum("ij,ij->i", z[rows], z[cols])
        drop = np.argsort(scores, kind="stable")[:n_drop]
    elif mode == "random":
        drop = np.random.default_rng(seed).choice(len(rows), n_drop, replace=False)
    else:
        raise ValueError("mode must be 'similarity' or 'random'")
    keep = np.ones(len(rows), dtype=bool)
    keep[drop] = False
    r, c = rows[keep], cols[keep]
    kept = sparse.coo_matrix(
        (np.ones(2 * len(r), dtype=np.float32), (np.r_[r, c], np.r_[c, r])),
        shape=adjacency.shape,
    )
    return kept.tocsr()


def ppr_diffusion(
    sym_normalized: sparse.spmatrix, alpha: float = 0.2, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Personalized PageRank diffusion A^d = α(I − (1 − α)S)^{-1} (Eq. 3).

    Args:
        sym_normalized: S = D^{-1/2}(A + I)D^{-1/2}.
        alpha: teleport probability (0.2, or 0.1 for PUBMED).
        device: device used for the dense inverse (a GPU is much faster).

    Returns:
        Dense float32 tensor (N, N) on device.
    """
    s = torch.from_numpy(sym_normalized.toarray().astype(np.float32)).to(device)
    eye = torch.eye(s.shape[0], device=device)
    return alpha * torch.linalg.inv(eye - (1.0 - alpha) * s)


# =============================================================================
# 2. Experiment variants
# =============================================================================

PAPER_DATASETS = ("dblp", "cite", "acm", "amap", "pubmed", "corafull")

# Ten seeds as in the paper where affordable; fewer on the large graphs.
SEEDS = {"dblp": 10, "cite": 10, "acm": 10, "amap": 5, "pubmed": 3, "corafull": 3, "wiki": 10}

# Per-dataset overrides. PUBMED and CORAFULL (~19.7k nodes) subsample L_N and
# the structure term to fit a 16 GB GPU and evaluate less often.
OVERRIDES = {
    "pubmed": {"node_sample": 4096, "eval_every": 50},
    "corafull": {"node_sample": 4096, "eval_every": 50},
    "wiki": {"lr": 1e-4},  # not in the paper; DBLP setting reused without tuning
}

BASELINE = dict(use_scr=False, use_fcr=False, use_prop=False, view_mode="single")
TABLE4_VARIANTS = {
    "Baseline": BASELINE,
    "Baseline-P": dict(BASELINE, use_prop=True),
    "Baseline-D": dict(use_scr=True, use_fcr=True, use_prop=False, view_mode="paper"),
    "Baseline-P-D": dict(use_scr=True, use_fcr=True, use_prop=True, view_mode="paper"),
}
FIG5_VARIANTS = {
    "Baseline": BASELINE,
    "Baseline-F": dict(use_scr=False, use_fcr=True, use_prop=False, view_mode="paper"),
    "Baseline-S": dict(use_scr=True, use_fcr=False, use_prop=False, view_mode="paper"),
    "Baseline-F-S": TABLE4_VARIANTS["Baseline-D"],
}


def configs(dataset: str, n_seeds: int | None = None, **kwargs) -> list:
    """Configs for every seed of a dataset with the default overrides applied.

    Args:
        dataset: dataset name.
        n_seeds: number of seeds (default from SEEDS).
        **kwargs: Config fields for the variant; they take precedence.

    Returns:
        List of Config, one per seed.
    """
    from .model import Config

    n = SEEDS.get(dataset, 10) if n_seeds is None else n_seeds
    fields = {**OVERRIDES.get(dataset, {}), **kwargs}
    return [Config(dataset=dataset, seed=s, **fields) for s in range(n)]


def run_variants(dataset: str, variants: dict, n_seeds: int | None = None, cache: str | None = None, **extra) -> dict:
    """Run each variant on one dataset over its seeds, using the shared cache.

    Args:
        dataset: dataset name.
        variants: {name: Config keyword arguments}.
        n_seeds: number of seeds (default from SEEDS).
        cache: JSON cache name (default "<dataset>.json", shared by notebooks).
        **extra: extra Config fields applied to every variant (e.g. epochs=20 for a smoke test).

    Returns:
        {variant name: list of run results}.
    """
    from .model import run_many

    results = {}
    for name, kw in variants.items():
        results[name] = run_many(configs(dataset, n_seeds, **kw, **extra), cache or f"{dataset}.json")
        stats = summarize(results[name])
        print(f"{dataset:9s} {name:14s}", "  ".join(f"{m} {v[0]:.2f}±{v[1]:.2f}" for m, v in stats.items()))
    return results


# =============================================================================
# 3. Reporting
# =============================================================================

def _rows(*values):
    """Build {metric: (mean, std)} from ACC, NMI, ARI, F1 mean/std pairs."""
    return dict(zip(METRICS, values))


# Table 4 of the paper: Baseline (DFCN), -P (propagated regularization),
# -D (DICR), -P-D (full DCRN).
PAPER_TABLE4 = {
    "dblp": {
        "Baseline": _rows((76.00, 0.80), (43.70, 1.00), (47.00, 1.50), (75.70, 0.80)),
        "Baseline-P": _rows((77.00, 0.41), (44.98, 0.56), (48.95, 0.48), (76.77, 0.38)),
        "Baseline-D": _rows((79.63, 0.27), (48.51, 0.84), (53.48, 0.51), (79.26, 0.28)),
        "Baseline-P-D": _rows((79.66, 0.25), (48.95, 0.44), (53.60, 0.46), (79.28, 0.26)),
    },
    "cite": {
        "Baseline": _rows((69.50, 0.20), (43.90, 0.20), (45.50, 0.30), (64.30, 0.20)),
        "Baseline-P": _rows((70.07, 0.21), (44.75, 0.40), (46.52, 0.36), (65.03, 0.23)),
        "Baseline-D": _rows((70.88, 0.19), (45.92, 0.35), (47.73, 0.29), (65.79, 0.20)),
        "Baseline-P-D": _rows((70.86, 0.18), (45.86, 0.35), (47.64, 0.30), (65.83, 0.21)),
    },
    "acm": {
        "Baseline": _rows((90.90, 0.20), (69.40, 0.40), (74.90, 0.40), (90.80, 0.20)),
        "Baseline-P": _rows((91.57, 0.12), (70.82, 0.25), (76.68, 0.28), (91.53, 0.12)),
        "Baseline-D": _rows((91.91, 0.21), (71.56, 0.61), (77.50, 0.53), (91.90, 0.21)),
        "Baseline-P-D": _rows((91.93, 0.20), (71.56, 0.52), (77.56, 0.52), (91.94, 0.20)),
    },
    "amap": {
        "Baseline": _rows((76.88, 0.80), (69.21, 1.00), (58.98, 0.84), (71.58, 0.31)),
        "Baseline-P": _rows((79.01, 0.01), (72.29, 0.01), (62.10, 0.01), (73.09, 0.00)),
        "Baseline-D": _rows((79.95, 0.04), (73.69, 0.05), (63.70, 0.05), (73.84, 0.03)),
        "Baseline-P-D": _rows((79.94, 0.13), (73.70, 0.24), (63.69, 0.20), (73.82, 0.12)),
    },
    "pubmed": {
        "Baseline": _rows((68.89, 0.07), (31.43, 0.13), (30.64, 0.11), (68.10, 0.07)),
        "Baseline-P": _rows((69.43, 0.05), (31.98, 0.12), (31.35, 0.12), (68.54, 0.06)),
        "Baseline-D": _rows((69.74, 0.06), (32.04, 0.06), (31.14, 0.11), (68.81, 0.07)),
        "Baseline-P-D": _rows((69.87, 0.07), (32.20, 0.08), (31.41, 0.12), (68.94, 0.08)),
    },
    "corafull": {
        "Baseline": _rows((37.51, 0.81), (51.30, 0.41), (24.46, 0.48), (31.22, 0.87)),
        "Baseline-P": _rows((37.04, 0.71), (51.90, 0.26), (24.13, 0.51), (30.35, 0.87)),
        "Baseline-D": _rows((38.23, 0.59), (50.85, 0.36), (24.83, 0.37), (31.34, 0.81)),
        "Baseline-P-D": _rows((38.80, 0.60), (51.91, 0.35), (25.25, 0.49), (31.68, 0.76)),
    },
}

# Figure 5 is a bar chart without printed values. Baseline-F-S equals
# Baseline-D of Table 4. The text states only that Baseline-S improves ACC on
# DBLP by 3.60 points, and that Baseline-F is worse than Baseline on DBLP and CORAFULL.
PAPER_FIG5 = {
    name: {
        "Baseline": rows["Baseline"],
        "Baseline-F": {},
        "Baseline-S": {"ACC": (76.00 + 3.60, math.nan)} if name == "dblp" else {},
        "Baseline-F-S": rows["Baseline-D"],
    }
    for name, rows in PAPER_TABLE4.items()
}

# Table 3 of the paper: full DCRN.
PAPER_DCRN = {name: rows["Baseline-P-D"] for name, rows in PAPER_TABLE4.items()}


def fmt(mean: float, std: float = math.nan) -> str:
    """Format 'mean±std' with two decimals, or '—' when missing."""
    if mean is None or math.isnan(mean):
        return "—"
    return f"{mean:.2f}" if math.isnan(std) else f"{mean:.2f}±{std:.2f}"


def comparison_table(results: dict, paper: dict, which: str = "final") -> pd.DataFrame:
    """Long table of paper vs. reproduced values with the relative error.

    Relative error = (ours − paper) / paper × 100.

    Args:
        results: {variant: list of `train` outputs}.
        paper: {variant: {metric: (mean, std)}}; missing entries print '—'.
        which: "final" or "best".

    Returns:
        DataFrame with Variant, Metric, Paper, Ours and Rel. error (%).
    """
    rows = []
    for name, runs in results.items():
        ours = summarize(runs, which)
        for m in METRICS:
            p_mean, p_std = paper.get(name, {}).get(m, (math.nan, math.nan))
            o_mean, o_std = ours[m]
            err = (o_mean - p_mean) / p_mean * 100 if not math.isnan(p_mean) else math.nan
            rows.append({
                "Variant": name,
                "Metric": m,
                "Paper": fmt(p_mean, p_std),
                "Ours": fmt(o_mean, o_std),
                "Rel. error (%)": "—" if math.isnan(err) else f"{err:+.2f}",
            })
    return pd.DataFrame(rows)


def wide_table(results: dict, which: str = "final") -> pd.DataFrame:
    """Table 4 layout: rows are metrics, columns are variants (mean±std)."""
    return pd.DataFrame({
        name: {m: fmt(*summarize(runs, which)[m]) for m in METRICS} for name, runs in results.items()
    })


def bar_chart(results: dict, title: str, which: str = "final"):
    """Grouped bars per metric with standard deviation error bars (Figure 5 style)."""
    names = list(results)
    pos = np.arange(len(METRICS))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, name in enumerate(names):
        s = summarize(results[name], which)
        ax.bar(pos + (i + 0.5) * width - 0.4, [s[m][0] for m in METRICS], width,
               yerr=[s[m][1] for m in METRICS], capsize=3, label=name)
    ax.set_xticks(pos, METRICS)
    ax.set_ylabel("%")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def curve_chart(results: dict, metric: str = "ACC", title: str = ""):
    """Seed-averaged metric per evaluated epoch for each variant."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, runs in results.items():
        epochs = [h["epoch"] for h in runs[0]["history"]]
        ax.plot(epochs, np.mean([[h[metric] for h in r["history"]] for r in runs], axis=0), label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"{metric} (%)")
    ax.set_title(title or f"{metric} during training")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
