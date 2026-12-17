"""Measure what each mask removes at initialization, before any DCRN updates."""

import csv
from statistics import mean

import torch
from scipy import sparse

from scripts.run_dcrn import features_for
from src.augmentations import mask_edges
from src.data import load_dataset
from src.data.download import PROJECT, atomic_output
from src.diagnostics import _digest
from src.stopping import csv_text
from src.train import graph_tensors, load_pretrained


def audit_mask(graph, embedding, seed, mode):
    adjacency = graph.adjacency
    masked = mask_edges(adjacency, embedding, 0.1, seed=seed, mode=mode)
    removed = sparse.triu(adjacency - masked, k=1, format="coo")
    assert removed.nnz == round(0.1 * graph.edges)
    isolated = adjacency.getnnz(axis=1) == 0
    new = (masked.getnnz(axis=1) == 0) & ~isolated
    # Labels enter only after the removal set has been fixed.
    same = graph.labels[removed.row] == graph.labels[removed.col]
    return dict(
        mode=mode,
        removed=removed.nnz,
        initial_isolates=int(isolated.sum()),
        new_isolates=int(new.sum()),
        same_class_removed=int(same.sum()),
        same_class_pct=100 * float(same.mean()),
    )


@torch.no_grad()
def audit():
    base = PROJECT / "results/dfcn_diagnostics"
    rows = []
    for dataset, study in [("dblp", "validation"), ("acm", "branches_layers_transfer")]:
        graph = load_dataset(dataset, offline=True)
        x, adj = graph_tensors(features_for(graph), graph.adjacency)
        with (
            PROJECT / f"results/summaries/dcrn_{dataset}_gamma_{study}.csv"
        ).open() as stream:
            reference = {
                int(r["seed"]): r
                for r in csv.DictReader(stream)
                if float(r["gamma"]) == 1000
            }
        for seed in range(10):
            path = (
                base / f"dblp_validation/node/seed-{seed}/node.pt"
                if dataset == "dblp"
                else base
                / f"gamma_notebook/cpu/transfer/branches-layers/0-1000/trial-{seed}/seed-{seed}/joint.pt"
            )
            digest = _digest(path)
            if (
                reference[seed]["checkpoint_sha256"] != digest
                or reference[seed]["dataset_sha256"] != graph.spec.sha256
            ):
                raise ValueError(f"Unverified initialization {path}")
            z = load_pretrained(path).encode(x, adj).z.numpy()
            for mode in ("similarity", "random"):
                rows.append(
                    dict(
                        dataset=dataset,
                        seed=seed,
                        checkpoint_sha256=digest,
                        **audit_mask(graph, z, seed, mode),
                    )
                )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = audit()
    with atomic_output(PROJECT / "results/formal/edge_audit.csv") as tmp:
        tmp.write_text(csv_text(rows))
    for dataset in ("dblp", "acm"):
        for mode in ("similarity", "random"):
            group = [r for r in rows if r["dataset"] == dataset and r["mode"] == mode]
            print(
                dataset,
                mode,
                {key: mean(r[key] for r in group) for key in list(rows[0])[4:]},
            )
