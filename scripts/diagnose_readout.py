"""Compare frozen DFCN readouts on matched raw-feature checkpoints."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from src.data.download import atomic_output
from src.diagnostics import DEFAULT_OUTPUT, prepare_diagnostics
from src.evaluate import aggregate_results, evaluate_embeddings
from src.readout import graph_readouts
from src.stopping import csv_text
from src.train import graph_tensors, load_pretrained


def run_readouts(dataset, seed):
    """Reuse or pretrain one CPU checkpoint, then score every fixed readout."""
    graph, config, path, meta = prepare_diagnostics(dataset, seed, offline=True)
    model = load_pretrained(path)
    with torch.no_grad():
        encoded = model.encode(*graph_tensors(graph.features, graph.adjacency))
    views = graph_readouts(
        graph.features, graph.adjacency, encoded.z_ae, z_fused=encoded.z, seed=seed
    )
    identity = {
        key: meta[key]
        for key in ("dataset", "dataset_sha256", "seed", "checkpoint_sha256")
    }
    return [
        {
            **identity,
            "variant": variant,
            "width": values.shape[1],
            **evaluate_embeddings(
                values, graph.labels, graph.spec.classes, seed, n_init=config.n_init
            ),
        }
        for variant, values in views.items()
    ]


def summarize(rows, seeds):
    """Keep each comparison paired on dataset version, seed and checkpoint."""
    groups = defaultdict(list)
    identities = {}
    for row in rows:
        key = row["dataset"], row["seed"]
        identity = row["dataset_sha256"], row["checkpoint_sha256"]
        if identities.setdefault(key, identity) != identity:
            raise ValueError(
                "Readouts for a seed must share the same graph and checkpoint"
            )
        groups[row["dataset"], row["variant"]].append(row)
    for (dataset, variant), group in groups.items():
        stats = aggregate_results(group, expected_seeds=seeds)
        yield {
            "dataset": dataset,
            "variant": variant,
            "seeds": len(group),
            **{
                f"{metric}_{stat}_pct": round(100 * values[stat], 2)
                for metric, values in stats.items()
                for stat in ("mean", "std")
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("dblp", "acm", "cite"),
        default=["dblp", "acm"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--csv", type=Path, default=DEFAULT_OUTPUT / "dfcn_readout.csv")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            rows.extend(run_readouts(dataset, seed))
            print(f"Scored {dataset} seed {seed}", flush=True)
    summary = list(summarize(rows, args.seeds))
    with atomic_output(args.csv) as path:
        path.write_text(csv_text(rows))
    with atomic_output(args.csv.with_name(args.csv.stem + "_summary.csv")) as path:
        path.write_text(csv_text(summary))
    print(csv_text(summary))


if __name__ == "__main__":
    main()
