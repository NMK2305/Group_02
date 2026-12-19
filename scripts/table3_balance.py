"""Test only the relative scale of two fixed DFCN branches on AMAP."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from scripts.formal import folder, FROZEN
from scripts.run_dcrn import source_digest
from scripts.table3_trace import ORIGIN, profile, trace
from src.data import load_dataset
from src.data.download import atomic_output
from src.stopping import csv_text
from src.train import graph_tensors, load_pretrained


@torch.no_grad()
def measure(root, fresh=None, seeds=range(10)):
    """Scale the graph encoder once per seed, preserving directions and learned weights."""
    g = load_dataset("amap", offline=True)
    if fresh is None:
        manifest = json.loads((ORIGIN / "manifest.json").read_text())
    if source_digest() != FROZEN:
        raise ValueError("Source changed")
    x, adj = graph_tensors(g.features, g.adjacency)
    for seed in seeds:
        if fresh is not None:
            directory = fresh / str(seed)
            path = directory / f"joint-{x.shape[1]}-symmetric.pt"
            expected = json.loads((directory / "control.json").read_text())["meta"][
                "checkpoint"
            ]
        else:
            path = folder(root, "amap", seed) / "joint.pt"
            expected = manifest["files"][str(path.relative_to(root))]
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != expected:
            raise ValueError(path)
        if fresh is not None:
            yield from trace(g, x, adj, path, seed)
        model = load_pretrained(path)
        encoded = model.encode(x, adj)
        a, b = encoded.z_ae, encoded.z_igae
        ratio = float(a.norm(dim=1).mean() / b.norm(dim=1).mean())
        for label, scale in [("original", 1.0), ("matched", ratio)]:
            for stage in ["mixed", "full"]:
                values = model.fusion(a, b * scale, adj, stage=stage)
                scores = profile(values.numpy(), g.labels, g.spec.classes, seed)
                yield dict(
                    dataset="amap",
                    seed=seed,
                    split="pilot" if seed < 3 else "follow-up",
                    scale=scale,
                    condition=label,
                    stage=stage,
                    **scores,
                    checkpoint_sha256=sha,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/table3/original"))
    parser.add_argument("--new-checkpoints", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.new_checkpoints and not args.output:
        parser.error("Supply a separate output directory for fresh checkpoints")
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        rows = list(measure(args.original, args.new_checkpoints, args.seeds))
    if args.new_checkpoints:
        from scripts.notebook_tables import rebuild

        groups = {}
        for name, field, models in [
            ("branches", "stage", ["ae", "igae", "fused"]),
            ("fixed", "condition", ["original", "matched"]),
        ]:
            data = [
                dict(r, model=r[field])
                for r in rows
                if r.get(field) in models
                and (name == "branches" or r["stage"] == "full")
            ]
            groups[name] = dict(
                rows=data,
                datasets=["amap"],
                models=models,
                seeds=args.seeds,
                references={models[-1]: models[-2]},
            )
        rebuild(groups, args.output, show=False)
        raise SystemExit(0)
    with atomic_output(ORIGIN.parent / "amap_balance.csv") as tmp:
        tmp.write_text(csv_text(rows))
