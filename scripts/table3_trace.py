"""Exploratory readouts of the preserved joint checkpoints before any fine-tuning."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.formal import ORIGINAL, folder, FROZEN
from scripts.run_dcrn import features_for, source_digest
from src.data import load_dataset
from src.data.download import atomic_output
from src.evaluate import cluster_embeddings
from src.metrics import evaluate_clustering
from src.train import graph_tensors, load_pretrained
from src.stopping import csv_text

ORIGIN = Path("results/table3/original")
STAGES = ("ae", "igae", "mixed", "local", "fused")


def profile(z, labels, classes, seed):
    """Measure geometry and seeded K-means on a fixed node representation."""
    ids = cluster_embeddings(z, classes, seed)
    share = np.bincount(ids, minlength=classes) / len(ids)
    occupied = share[share > 0]
    sigmas = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    p = sigmas[sigmas > 0].astype(float)
    if len(p):
        p /= p.sum()
    return dict(
        **evaluate_clustering(labels, ids),
        occupied=len(occupied),
        largest=float(share.max()),
        entropy=float(-occupied @ np.log(occupied) / np.log(classes)),
        mean_norm=float(np.linalg.norm(z, axis=1).mean()),
        effective_rank=float(np.exp(-p @ np.log(p))) if len(p) else 0.0,
    )


@torch.no_grad()
def trace(graph, x, adj, path, seed):
    """Read five representations from identical weights without optimizer steps."""
    model = load_pretrained(path)
    encoded = model.encode(x, adj)
    a, b = encoded.z_ae, encoded.z_igae
    vectors = (
        a,
        b,
        model.fusion(a, b, adj, stage="mixed"),
        model.fusion(a, b, adj, stage="local"),
        encoded.z,
    )
    centers = model.centers
    nearest = torch.cdist(encoded.z, centers).argmin(dim=1)
    count = len(nearest.unique())
    for stage, values in zip(STAGES, vectors, strict=True):
        yield dict(
            dataset=graph.spec.name,
            seed=seed,
            stage=stage,
            initialized_centers_used=count,
            beta=float(model.fusion.beta),
            **profile(values.numpy(), graph.labels, graph.spec.classes, seed),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/table3/original"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/table3/diagnostics")
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=ORIGINAL,
        default=["amap", "dblp", "pubmed", "acm", "cite", "corafull"],
    )
    args = parser.parse_args()
    manifest = json.loads((ORIGIN / "manifest.json").read_text())
    if source_digest() != FROZEN or FROZEN != manifest["src_sha256"]:
        raise ValueError("Frozen source changed")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        for name in args.datasets:
            graph = load_dataset(name, offline=True)
            x, adj = graph_tensors(features_for(graph), graph.adjacency)
            rows = []
            for seed in range(10):
                path = folder(args.original, name, seed) / "joint.pt"
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != manifest["files"][str(path.relative_to(args.original))]:
                    raise ValueError(path)
                for row in trace(graph, x, adj, path, seed):
                    rows.append(dict(**row, checkpoint_sha256=digest))
                print(
                    name,
                    seed,
                    [round(r["acc"] * 100, 2) for r in rows[-5:]],
                    flush=True,
                )
                with atomic_output(args.output / f"{name}.csv") as tmp:
                    tmp.write_text(csv_text(rows))
            del x, adj, graph


if __name__ == "__main__":
    main()
