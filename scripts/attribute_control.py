"""Independent raw-attribute K-means control for Table 3 and Wiki."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from scripts.run_dcrn import source_digest
from src.data import DATASETS, load_dataset
from src.data.download import PROJECT, atomic_output
from src.evaluate import evaluate_embeddings, aggregate_results
from src.stopping import csv_text


def export_attributes(root):
    """Rebuild the table from completed seeds, including interrupted groups."""
    rows = []
    source = source_digest()
    for dataset, spec in DATASETS.items():
        group = []
        for path in sorted((root / "runs" / "attributes" / dataset).glob("*.json")):
            r = json.loads(path.read_text())
            if (
                r["seed"] not in range(10)
                or r["seed"] != int(path.stem)
                or r["dataset"] != dataset
                or r["dataset_sha256"] != spec.sha256
                or r["n_init"] != 20
                or r["model"] != "K-Means"
                or r["source"] != source
            ):
                raise ValueError(f"Invalid control {path}")
            group.append(r)
        if group:
            aggregate_results(group)
            rows.extend(group)
    if rows:
        with atomic_output(root / "attributes.csv") as tmp:
            tmp.write_text(csv_text(rows))


def main():
    """Run K-means on raw attributes for 10 seeds and export attributes.csv.

    Completed seeds are read back and checked instead of recomputed.

    Returns:
        None. Writes runs/attributes/<dataset>/<seed>.json and attributes.csv.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results/formal")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=["dblp", "cite", "acm", "amap", "wiki", "pubmed", "corafull"],
    )
    args = parser.parse_args()
    source = source_digest()
    with threadpool_limits(limits=1):
        for name in dict.fromkeys(args.datasets):
            graph = load_dataset(name, offline=True)
            spec = DATASETS[name]
            group = []
            for seed in range(10):
                path = args.output / "runs" / "attributes" / name / f"{seed}.json"
                identity = dict(
                    dataset=name,
                    dataset_sha256=spec.sha256,
                    seed=seed,
                    model="K-Means",
                    source=source,
                    n_init=20,
                )
                if path.exists():
                    row = json.loads(path.read_text())
                    if any(row[k] != v for k, v in identity.items()):
                        raise ValueError(f"Incompatible cached trial {path}")
                else:
                    scores = evaluate_embeddings(
                        graph.features, graph.labels, spec.classes, seed, n_init=20
                    )
                    row = dict(**identity, **scores)
                    with atomic_output(path) as tmp:
                        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
                group.append(row)
                print(name, seed, row["acc"], flush=True)
            aggregate_results(group, expected_seeds=range(10))
            export_attributes(args.output)


if __name__ == "__main__":
    main()
