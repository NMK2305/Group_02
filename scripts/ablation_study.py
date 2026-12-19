"""Train controlled variants with shared PCA pretraining and paired seeds.

Each independent experiment has its own output root. The checkpoint is shared
within a dataset. The evaluation labels are read only after the model update.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from torch.nn import functional as F


from scripts import formal
from scripts import run_dcrn as runner
from src.augmentations import corrupt_features, ppr_diffusion
from src.data import DATASETS, load_dataset
from src.data.download import atomic_output
from src.diagnostics import _digest
from src.evaluate import cluster_embeddings, evaluate_clustering
from src.losses import soft_assignments, target_distribution, triplet_kl
from src.losses.dicr import correlation_loss, propagation_loss
from src.losses.reconstruction import graph_losses
from src.models import DFCN
from src.models.dfcn import Embeddings
from src.train import _step, adjacency_tensor, revised_dblp
from src.train_dcrn import SINGLE_VIEW, VARIANTS


PIPELINE = "shared-pca-pretraining"
VIEW = "DCRN-A-V"
EDGE, EDGE_RANDOM = "Edge-10", "Random-E10"
VARIANT_BY_MODEL = {
    **formal.MODELS,
    VIEW: "Baseline-P-D",
    EDGE: "Baseline-P-D",
    EDGE_RANDOM: "Baseline-P-D",
}
STUDIES = {
    "propagation": ("DFCN", "Baseline-P", "Baseline-D", "DCRN-A"),
    "correlation": ("DFCN", "Baseline-S", "Baseline-F", "Baseline-D"),
    "correlation_ten": ("DFCN", "Baseline-S", "Baseline-F", "Baseline-D"),
    "wiki_shared": ("DFCN", "DCRN-A"),
    "edges": ("DCRN-A", "Random-10", EDGE, EDGE_RANDOM),
}
PRETRAIN_SEED = 1
SCHEDULE = dict(ae=100, igae=50, joint=100, finetune=400)
SMOKE = dict(ae=1, igae=1, joint=1, finetune=2)
LAMBDA, GAMMA, NOISE, EDGE_DROP = 10.0, 1e3, 0.1, 0.1


def input_features(graph):
    """Project the loader's attributes with PCA, as in the authors' preprocessing.

    Args:
        graph: Loaded dataset.

    Returns:
        Float32 array of shape (N, 50) for DBLP and (N, 100) otherwise.
    """
    width = 50 if graph.spec.name == "dblp" else 100
    x = graph.features.toarray().astype("float64")
    return PCA(width, random_state=0).fit_transform(x).astype("float32")


def sparse_tensor(matrix, device):
    """Convert a SciPy matrix to a coalesced float32 sparse COO tensor.

    Args:
        matrix: SciPy sparse matrix, shape (N, N).
        device: Torch device name.

    Returns:
        Sparse COO tensor on device.
    """
    coo = sparse.coo_matrix(matrix)
    index = torch.as_tensor(np.vstack((coo.row, coo.col)), dtype=torch.long)
    values = torch.as_tensor(coo.data, dtype=torch.float32)
    return (
        torch.sparse_coo_tensor(index, values, coo.shape, check_invariants=False)
        .coalesce()
        .to(device)
    )


def symmetric_with_loops(graph):
    """Return D^-1/2 (G + I) D^-1/2 with D from the row sums of G + I (equation 2).

    Args:
        graph: Possibly asymmetric binary adjacency without self-loops.

    Returns:
        Normalized CSR matrix.
    """
    looped = sparse.csr_matrix(graph, dtype=np.float64) + sparse.identity(
        graph.shape[0], format="csr"
    )
    scale = 1 / np.sqrt(np.asarray(looped.sum(axis=1)).ravel())
    return sparse.diags(scale) @ looped @ sparse.diags(scale)


class Graphs:
    """Graph operators shared by every seed and model of one dataset.

    Attributes:
        adjacency: Raw binary adjacency (CSR, no self-loops).
        raw: Raw adjacency as a sparse tensor, used by IGAE pretraining.
        row: Ã = D⁻¹(A + I), row-normalized sparse tensor.
        diffused: Dense PPR diffusion matrix Aᵈ.
    """

    def __init__(self, adjacency, alpha, device):
        self.adjacency = sparse.csr_matrix(adjacency, dtype=np.float32)
        self.raw = sparse_tensor(self.adjacency, device)
        self.row = adjacency_tensor(self.adjacency, device=device, normalization="row")
        symmetric = adjacency_tensor(
            self.adjacency, device=device, normalization="symmetric"
        )
        self.diffused = ppr_diffusion(symmetric, alpha)


def drop_edges(adjacency, z_igae, fraction, *, random=False, seed=0):
    """Remove each node's links to its least cosine-similar nodes.

    For every node i, the round(fraction * N) nodes with the lowest cosine
    similarity to i are found, and the links from i to those nodes are removed.
    With random=True the same number of links is removed uniformly instead.

    Args:
        adjacency: Raw binary adjacency (CSR), shape (N, N).
        z_igae: Clean IGAE embedding used for the similarity, shape (N, k).
        fraction: Share of nodes considered dissimilar per row.
        random: Remove the same number of links chosen at random.
        seed: Seed for the random control.

    Returns:
        Tuple (graph, removed): the masked adjacency A ⊙ M (CSR, possibly
        asymmetric) and the number of removed directed links.
    """
    n = adjacency.shape[0]
    k = int(round(fraction * n))
    rows, cols = adjacency.nonzero()
    removed = np.zeros(len(rows), dtype=bool)
    if k:
        unit = F.normalize(z_igae, dim=1)
        for start in range(0, n, 2048):
            stop = min(n, start + 2048)
            lowest = (unit[start:stop] @ unit.T).topk(k, dim=1, largest=False).indices
            flag = torch.zeros(stop - start, n, dtype=torch.bool, device=unit.device)
            flag.scatter_(1, lowest, True)
            chosen = (rows >= start) & (rows < stop)
            r = torch.as_tensor(rows[chosen] - start, device=unit.device)
            c = torch.as_tensor(cols[chosen], device=unit.device)
            removed[chosen] = flag[r, c].cpu().numpy()
    count = int(removed.sum())
    if random:
        removed[:] = False
        removed[np.random.default_rng(seed).choice(len(rows), count, replace=False)] = (
            True
        )
    keep = ~removed
    graph = sparse.csr_matrix(
        (np.ones(keep.sum(), np.float32), (rows[keep], cols[keep])), shape=(n, n)
    )
    return graph, count


def drop_edge_share(adjacency, z_igae, fraction, *, random=False, seed=0):
    """Remove a share of the existing edges: the least cosine-similar ones, or random ones.

    Each undirected edge {i, j} is scored by the cosine similarity of the
    clean IGAE embeddings of i and j, and the round(fraction * E) edges with
    the lowest score are removed in both directions. With random=True the
    same number of edges is removed uniformly instead.

    Args:
        adjacency: Raw binary symmetric adjacency (CSR, no self-loops), shape (N, N).
        z_igae: Clean IGAE embedding used for the similarity, shape (N, k).
        fraction: Share of undirected edges to remove.
        random: Remove the same number of edges at random.
        seed: Seed for the random control.

    Returns:
        Tuple (graph, removed): the symmetric masked adjacency (CSR) and the
        number of removed directed links (twice the removed edges).
    """
    n = adjacency.shape[0]
    upper = sparse.triu(adjacency, k=1).tocoo()
    rows, cols = upper.row, upper.col
    count = int(round(fraction * len(rows)))
    if random:
        drop = np.random.default_rng(seed).choice(len(rows), count, replace=False)
    else:
        unit = F.normalize(z_igae, dim=1)
        score = torch.cat(
            [
                (
                    unit[torch.as_tensor(rows[i : i + 65536], device=unit.device)]
                    * unit[torch.as_tensor(cols[i : i + 65536], device=unit.device)]
                ).sum(1)
                for i in range(0, len(rows), 65536)
            ]
        )
        drop = torch.argsort(score, stable=True)[:count].cpu().numpy()
    keep = np.ones(len(rows), dtype=bool)
    keep[drop] = False
    r, c = rows[keep], cols[keep]
    graph = sparse.csr_matrix(
        (np.ones(2 * len(r), np.float32), (np.r_[r, c], np.r_[c, r])), shape=(n, n)
    )
    return graph, 2 * count


def readout(z, groups):
    """Average K contiguous blocks of nodes; the last block takes the remainder.

    Args:
        z: Node embeddings, shape (N, d).
        groups: Number of blocks K, 1 <= K <= N.

    Returns:
        Cluster-level embedding, shape (d, K).
    """
    step = len(z) // groups
    blocks = [z[i * step : (i + 1) * step] for i in range(groups - 1)] + [
        z[(groups - 1) * step :]
    ]
    return torch.stack([block.mean(0) for block in blocks], dim=1)


def build_model(input_dim, classes, nodes, device):
    """Build the DFCN backbone with the authors' layer sizes.

    Args:
        input_dim: Feature width after PCA.
        classes: Number of clusters.
        nodes: Number of nodes, for node-specific fusion weights.
        device: Torch device name.

    Returns:
        DFCN with AE 128-256-512-20 (LeakyReLU 0.2), IGAE 128-256-20 (tanh) and
        per-node fusion weights.
    """
    _, options = revised_dblp(nodes)
    return DFCN(input_dim, classes, latent_dim=20, block_size=1024, **options).to(
        device
    )


def pretrain(x, graphs, classes, epochs, device):
    """Pretrain AE, then IGAE, then both jointly, as in the authors' release.

    Args:
        x: Input features on device, shape (N, d).
        graphs: Graph operators of the dataset.
        classes: Number of clusters.
        epochs: Dict with "ae", "igae" and "joint" epoch counts.
        device: Torch device name.

    Returns:
        Tuple (model, losses): the pretrained DFCN and the per-epoch loss of
        each stage.
    """
    torch.manual_seed(PRETRAIN_SEED)
    np.random.seed(PRETRAIN_SEED)
    model = build_model(x.shape[1], classes, len(x), device)
    losses = dict(ae=[], igae=[], joint=[])

    optimizer = torch.optim.Adam(model.ae.parameters(), lr=1e-3)
    order = torch.Generator().manual_seed(PRETRAIN_SEED)
    for _ in range(epochs["ae"]):
        values = []
        for batch in torch.randperm(len(x), generator=order).split(256):
            features = x[batch.to(device)]
            _, x_hat = model.ae(features)
            values.append(_step(10 * F.mse_loss(x_hat, features), optimizer))
        losses["ae"].append(float(np.mean(values)))

    optimizer = torch.optim.Adam(model.igae.parameters(), lr=1e-3)
    for _ in range(epochs["igae"]):
        z, z_hat = model.igae(x, graphs.raw)
        weighted, structure = graph_losses(
            z, z_hat, x, graphs.raw, mean=True, sigmoid=True
        )
        losses["igae"].append(_step(weighted + 0.1 * structure, optimizer))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs["joint"]):
        out = model(x, graphs.row)
        weighted, structure = graph_losses(
            out.z_igae, out.z_hat, x, graphs.row, mean=True, sigmoid=True
        )
        loss = (
            F.mse_loss(out.x_hat, x)
            + 0.1 * weighted
            + 0.01 * structure
            + 0.1 * F.mse_loss(out.z_ae, out.z_igae)
        )
        losses["joint"].append(_step(loss, optimizer))
    return model, losses


def pretrained(root, dataset, x, graphs, classes, device, smoke):
    """Load the dataset's joint checkpoint, pretraining it on first use.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        x: Input features on device.
        graphs: Graph operators of the dataset.
        classes: Number of clusters.
        device: Torch device name.
        smoke: Use the short smoke schedule.

    Returns:
        Tuple (path, digest) of joint.pt and its SHA-256.

    Raises:
        ValueError: If a saved checkpoint comes from another setup or changed.
    """
    folder = root / "pretrain" / dataset
    path, receipt = folder / "joint.pt", folder / "joint.json"
    identity = dict(
        pipeline=PIPELINE,
        dataset=dataset,
        dataset_sha256=DATASETS[dataset].sha256,
        seed=PRETRAIN_SEED,
        device=device,
        torch=str(torch.__version__),
        smoke=smoke,
        epochs={
            k: v for k, v in (SMOKE if smoke else SCHEDULE).items() if k != "finetune"
        },
    )
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if {k: saved.get(k) for k in identity} != identity or saved[
            "sha256"
        ] != _digest(path):
            raise ValueError(f"Pretrained checkpoint or runtime changed in {folder}")
        return path, saved["sha256"]
    print("Pretraining", dataset, flush=True)
    model, losses = pretrain(x, graphs, classes, identity["epochs"], device)
    folder.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as tmp:
        torch.save(model.state_dict(), tmp)
    digest = _digest(path)
    formal.save(receipt, dict(**identity, sha256=digest, losses=losses))
    return path, digest


def initialize(path, x, graphs, classes, seed, device):
    """Load the joint checkpoint and set the cluster centers with K-means.

    Args:
        path: joint.pt of the dataset.
        x: Input features on device.
        graphs: Graph operators of the dataset.
        classes: Number of clusters.
        seed: K-means random state.
        device: Torch device name.

    Returns:
        Tuple (state, z_igae): the initialized state dict and the clean IGAE
        embedding used for edge removal.
    """
    model = build_model(x.shape[1], classes, len(x), device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    with torch.no_grad():
        clean = model.encode(x, graphs.row)
    z = clean.z.cpu().numpy()
    labels = cluster_embeddings(z, classes, seed)
    centers = np.stack([z[labels == c].mean(0) for c in range(classes)])
    model.centers.data.copy_(torch.as_tensor(centers, device=device))
    return {k: v.clone() for k, v in model.state_dict().items()}, clean.z_igae


def finetune(
    model,
    x,
    graphs,
    masked,
    *,
    variant,
    lr,
    epochs,
    classes,
    labels,
    seed,
    interval,
    view_propagation=False,
):
    """Train one variant with equation 12 and score K-means along the way.

    Args:
        model: Initialized DFCN, updated in place.
        x: Clean input features on device, shape (N, d).
        graphs: Graph operators of the dataset.
        masked: Normalized edge-masked adjacency Aᵐ (unused by single-view variants).
        variant: Key of src.train_dcrn.VARIANTS.
        lr: Adam learning rate.
        epochs: Number of fine-tuning epochs.
        classes: Number of clusters.
        labels: Ground-truth labels, used only for scoring.
        seed: Seed for the feature noise and K-means.
        interval: Score every this many epochs, and at the last epoch.
        view_propagation: Compute L_R per view on that view's own graph
            (Aᵐ and Aᵈ) instead of on the fused Z with Ã (variant DCRN-A-V).

    Returns:
        Tuple (losses, history, final_z): per-epoch loss terms, the scores at
        each scored epoch and the fused embedding of the last training pass.
    """
    torch.manual_seed(seed)
    active = VARIANTS[variant]
    two_views = variant not in SINGLE_VIEW
    noise = torch.Generator(device=x.device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = {k: [] for k in ("total", "reconstruction", "kl", *active)}
    history = []
    for epoch in range(1, epochs + 1):
        terms = {}
        if two_views:
            a = model.encode(corrupt_features(x, NOISE, noise), masked)
            b = model.encode(corrupt_features(x, NOISE, noise), graphs.diffused)
            fused = Embeddings(
                (a.z_ae + b.z_ae) / 2, (a.z_igae + b.z_igae) / 2, (a.z + b.z) / 2
            )
            out = model.decode(fused, graphs.diffused)
            if "sample" in active:
                terms["sample"] = correlation_loss(a.z, b.z)
            if "feature" in active:
                terms["feature"] = correlation_loss(
                    readout(a.z, classes), readout(b.z, classes)
                )
        else:
            out = model(x, graphs.row)
        if "propagation" in active and view_propagation and two_views:
            terms["propagation"] = (
                propagation_loss(a.z, masked) + propagation_loss(b.z, graphs.diffused)
            ) / 2
        elif "propagation" in active:
            terms["propagation"] = propagation_loss(out.z, graphs.row)
        weighted, structure = graph_losses(
            out.z_igae, out.z_hat, x, graphs.row, mean=True, sigmoid=True
        )
        terms["reconstruction"] = F.mse_loss(out.x_hat, x) + weighted + 0.1 * structure
        with torch.no_grad():
            target = target_distribution(soft_assignments(out.z, model.centers))
        terms["kl"] = triplet_kl(out, model.centers, target, mean=True, mode="mixture")
        loss = (
            terms["reconstruction"]
            + LAMBDA * terms["kl"]
            + terms.get("sample", 0)
            + terms.get("feature", 0)
            + GAMMA * terms.get("propagation", 0)
        )
        z = out.z.detach()
        losses["total"].append(_step(loss, optimizer))
        for name, value in terms.items():
            losses[name].append(value.item())
        if epoch % interval == 0 or epoch == epochs:
            predictions = cluster_embeddings(z.cpu().numpy(), classes, seed)
            history.append(
                dict(epoch=epoch, **evaluate_clustering(labels, predictions))
            )
    return losses, history, z.cpu().numpy()


def internal_scores(z, predictions):
    """Compute label-free cluster quality on an embedding.

    Args:
        z: Node embeddings, shape (N, k).
        predictions: K-means cluster IDs, shape (N,).

    Returns:
        Dict with "silhouette", "davies_bouldin" and "calinski_harabasz",
        or an empty dict if fewer than two clusters were found.
    """
    if len(set(predictions)) < 2:
        return {}
    return dict(
        silhouette=float(silhouette_score(z, predictions)),
        davies_bouldin=float(davies_bouldin_score(z, predictions)),
        calinski_harabasz=float(calinski_harabasz_score(z, predictions)),
    )


def run_dataset_seed(root, dataset, seed, models, device, smoke):
    """Train every requested model of one dataset and seed; finished ones are skipped.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        seed: Seed in 0-9.
        models: Pipeline model names (see VARIANT_BY_MODEL).
        device: "cpu" or "cuda".
        smoke: Use the short smoke schedule.

    Returns:
        None. Writes <model>.json and <model>.best.json per model.
    """
    directory = formal.folder(root, dataset, seed)
    todo = [m for m in models if not (directory / f"{m}.json").exists()]
    if todo:
        graph = load_dataset(dataset, offline=True)
        classes = graph.spec.classes
        alpha = 0.1 if dataset == "pubmed" else 0.2
        x = torch.as_tensor(input_features(graph), device=device)
        graphs = Graphs(graph.adjacency, alpha, device)
        path, digest = pretrained(root, dataset, x, graphs, classes, device, smoke)
        state, z_igae = initialize(path, x, graphs, classes, seed, device)
        schedule = SMOKE if smoke else SCHEDULE
        lr = runner.LEARNING_RATES[dataset]
        for name in todo:
            variant = VARIANT_BY_MODEL[name]
            random = name in (formal.RANDOM, EDGE_RANDOM)
            if name in (EDGE, EDGE_RANDOM):
                reduced, removed = drop_edge_share(
                    graphs.adjacency, z_igae, EDGE_DROP, random=random, seed=seed
                )
            else:
                reduced, removed = drop_edges(
                    graphs.adjacency, z_igae, EDGE_DROP, random=random, seed=seed
                )
            masked = sparse_tensor(symmetric_with_loops(reduced), device)
            model = build_model(x.shape[1], classes, len(x), device)
            model.load_state_dict(state)
            print("Starting", dataset, seed, name, flush=True)
            losses, history, z = finetune(
                model,
                x,
                graphs,
                masked,
                variant=variant,
                lr=lr,
                epochs=schedule["finetune"],
                classes=classes,
                labels=graph.labels,
                seed=seed,
                interval=10,
                view_propagation=name == VIEW,
            )
            final = history[-1]
            best = max(history, key=lambda r: r["acc"])
            directory.mkdir(parents=True, exist_ok=True)
            formal.save(
                directory / f"{name}.best.json",
                dict(
                    dataset=dataset,
                    seed=seed,
                    model=name,
                    every=10,
                    best=best,
                    final=final,
                    internal=internal_scores(z, cluster_embeddings(z, classes, seed)),
                    history=history,
                ),
            )
            config = dict(
                epochs=schedule["finetune"],
                lr=lr,
                gamma=GAMMA,
                kl_weight=LAMBDA,
                noise_std=NOISE,
                edge_drop=EDGE_DROP,
                readout_k=classes,
                alpha=alpha,
                pretraining=schedule,
            )
            formal.save(
                directory / f"{name}.json",
                dict(
                    pipeline=PIPELINE,
                    dataset=dataset,
                    dataset_sha256=graph.spec.sha256,
                    seed=seed,
                    experiment=name,
                    variant=variant,
                    smoke=smoke,
                    epoch=schedule["finetune"],
                    correlation_mode="aligned",
                    propagation_mode="views" if name == VIEW else "fused",
                    gamma=GAMMA,
                    edge_mode="random" if random else "similarity",
                    edge_rule="edges" if name in (EDGE, EDGE_RANDOM) else "nodes",
                    links_removed=removed,
                    links_total=int(graphs.adjacency.nnz),
                    config=config,
                    checkpoint_sha256=digest,
                    device=device,
                    torch_version=str(torch.__version__),
                    scores={k: v for k, v in final.items() if k != "epoch"},
                    best=best,
                    losses=losses,
                    gradients=[],
                ),
            )


def check(record, dataset, seed, model, smoke):
    """Reject a record from another pipeline, schedule or dataset, or an incomplete one.

    Args:
        record: Saved endpoint JSON.
        dataset: Expected dataset key.
        seed: Expected seed.
        model: Expected pipeline model name.
        smoke: Whether the record should come from a smoke run.

    Raises:
        ValueError: If the record does not match.
    """
    epochs = (SMOKE if smoke else SCHEDULE)["finetune"]
    expected = dict(
        pipeline=PIPELINE,
        dataset=dataset,
        dataset_sha256=DATASETS[dataset].sha256,
        seed=seed,
        experiment=model,
        variant=VARIANT_BY_MODEL[model],
        smoke=smoke,
        epoch=epochs,
    )
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{dataset} {seed} {model}: unexpected {key}")
    terms = {"total", "reconstruction", "kl", *VARIANTS[expected["variant"]]}
    losses = record["losses"]
    if set(losses) != terms or any(
        len(v) != epochs or not all(map(math.isfinite, v)) for v in losses.values()
    ):
        raise ValueError(f"{dataset} {seed} {model}: incomplete loss history")
    if not all(
        math.isfinite(record["scores"][k]) for k in ("acc", "nmi", "ari", "macro_f1")
    ):
        raise ValueError(f"{dataset} {seed} {model}: invalid scores")


def run_study(study, datasets, seeds, output, device, smoke=False):
    """Validate the checkpoint and every endpoint, including resumed runs."""
    from scripts.notebook_tables import write_rows

    allowed = {"edges": {"dblp", "acm"}, "wiki_shared": {"wiki"}}.get(
        study, {"dblp", "acm", "cite", "amap"}
    )
    if (
        not datasets
        or len(set(datasets)) != len(datasets)
        or not set(datasets) <= allowed
    ):
        raise ValueError("Choose distinct graphs in this study")
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not set(seeds) <= set(range(8 if study == "correlation" else 10))
    ):
        raise ValueError("Choose distinct matched seeds in this study")
    root = output / study
    rows = []
    for dataset in datasets:
        for seed in seeds:
            models = list(STUDIES[study])
            if study == "propagation" and dataset in ("dblp", "amap") and seed < 3:
                models.append(VIEW)
            run_dataset_seed(root, dataset, seed, models, device, smoke)
            digest = _digest(root / "pretrain" / dataset / "joint.pt")
            for model in models:
                directory = formal.folder(root, dataset, seed)
                record = json.loads((directory / f"{model}.json").read_text())
                check(record, dataset, seed, model, smoke)
                if (
                    record["checkpoint_sha256"] != digest
                    or record["device"] != device
                    or record["torch_version"] != str(torch.__version__)
                ):
                    raise ValueError(
                        "Checkpoint or environment differs within the paired comparison."
                    )
                rows.append(
                    dict(
                        dataset=dataset,
                        model=model,
                        seed=seed,
                        **record["scores"],
                        best_acc=record["best"]["acc"],
                        links_removed=record["links_removed"],
                    )
                )
            write_rows(root / "scores.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        run_study(**vars(args))


if __name__ == "__main__":
    main()
