"""Measure soft-assignment sharpness separately from final hard cluster counts."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
from threadpoolctl import threadpool_limits

from scripts.formal import folder
from scripts.run_dcrn import features_for, source_digest
from scripts.table3_report import ORIGINAL, DATASETS, digest
from src.data import load_dataset
from src.data.download import atomic_output
from src.losses import soft_assignments, target_distribution
from src.train import graph_tensors, load_pretrained
from src.stopping import csv_text


@torch.no_grad()
def measure(root):
    """Measure initial Student t assignments on clean graph inputs and compare saved KL traces."""
    manifest = json.loads((ORIGINAL / "manifest.json").read_text())
    if source_digest() != manifest["src_sha256"]:
        raise ValueError("Source mismatch")
    for name in DATASETS:
        g = load_dataset(name, offline=True)
        x, adj = graph_tensors(features_for(g), g.adjacency)
        for seed in range(10):
            d = folder(root, name, seed)
            for f in ("joint.pt", "DFCN.json", "DCRN-A.json"):
                path = d / f
                if digest(path) != manifest["files"][str(path.relative_to(root))]:
                    raise ValueError(path)
            model = load_pretrained(d / "joint.pt")
            emb = model.encode(x, adj)
            q = soft_assignments(emb.z.double(), model.centers.double())
            target = target_distribution(q)
            # A shared positive scale cannot change nearest-center distances' order.
            separation = float(torch.pdist(model.centers.double()).median())
            if separation <= 0:
                raise ValueError("Coincident median centers")
            scaled = soft_assignments(
                emb.z.double() / separation, model.centers.double() / separation
            )
            shifted = target_distribution(scaled)
            stats = dict(
                dataset=name,
                seed=seed,
                uniform=1 / g.spec.classes,
                peak=float(q.max(1).values.mean()),
                entropy=float(-(q * q.log()).sum(1).mean() / math.log(g.spec.classes)),
                target_shift=float((target - q).abs().sum(1).mean() / 2),
                center_separation=separation,
                unit_peak=float(scaled.max(1).values.mean()),
                unit_target_shift=float((shifted - scaled).abs().sum(1).mean() / 2),
                changed_ids=int((q.argmax(1) != scaled.argmax(1)).sum()),
            )
            for model_name in ("DFCN", "DCRN-A"):
                rec = json.loads((d / f"{model_name}.json").read_text())
                k = rec["losses"]["kl"]
                stats[model_name + "_initial_kl"] = k[0]
                stats[model_name + "_final_kl"] = k[-1]
                stats[model_name + "_mean_kl"] = mean(k)
            yield stats
        del x, adj, g


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("runs/table3/original"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        rows = []
        for row in measure(args.original):
            rows.append(row)
            if row["seed"] == 9:
                print(row["dataset"], mean(r["peak"] for r in rows[-10:]), flush=True)
    with atomic_output(ORIGINAL.parent / "analysis/assignment_confidence.csv") as tmp:
        tmp.write_text(csv_text(rows))
