"""Paired J4 comparison on the original 20-dimensional fused embedding."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from src.data.download import atomic_output
from src.diagnostics import DEFAULT_OUTPUT, _scores, prepare_diagnostics, study_variants
from src.evaluate import aggregate_results
from src.losses import ae_consistency
from src.metrics import METRICS
from src.stopping import csv_text
from src.train import (
    fine_tune,
    graph_tensors,
    initialize_centers,
    load_pretrained,
)

DATASETS = ("dblp", "acm", "amap")
WEIGHTS = {"J4": 0.0, "J4_consistency": 1.0}
EPOCHS = 100
OUTPUT = DEFAULT_OUTPUT / "consistency"


def run_pair(dataset, seed, output=OUTPUT):
    """Fit both variants from one initialization before consulting labels."""
    graph, base, checkpoint, meta = prepare_diagnostics(dataset, seed, offline=True)
    x, adj = graph_tensors(graph.features, graph.adjacency)
    shared = replace(
        base, finetune_epochs=EPOCHS, **study_variants(refresh_study=True)["J4"]
    )
    results, vectors = {}, {}
    for variant, weight in WEIGHTS.items():
        model = load_pretrained(checkpoint)
        config = replace(shared, ae_consistency_weight=weight)
        initialize_centers(model, x, adj, config, seed=seed)
        with torch.no_grad():
            reference = normalize(model.ae.encoder(x), dim=1)
        refresh = []
        history = fine_tune(
            model,
            x,
            adj,
            config,
            seed=seed,
            on_target=lambda epoch, target: refresh.append(epoch),
        )
        with torch.no_grad():
            model.eval()
            encoded = model.encode(x, adj)
            vectors[variant] = encoded.z.numpy()
            drift = ae_consistency(encoded.z_ae, reference, mean=True).item()
        results[variant] = dict(
            config=asdict(config),
            losses=history,
            refresh_epochs=refresh,
            ae_drift=drift,
        )
    for variant, z in vectors.items():
        results[variant]["scores"] = _scores(z, graph, seed, shared.n_init)
    pair = dict(**meta, results=results)
    with atomic_output(output / dataset / f"seed-{seed}.json") as path:
        path.write_text(json.dumps(pair, allow_nan=False) + "\n")
    return pair


def paired_rows(pair):
    """Reject changed schedules, incomplete fits and accidental control changes."""
    if set(pair["results"]) != set(WEIGHTS):
        raise ValueError("Both J4 variants are required")
    base = pair["results"]["J4"]["config"]
    if (
        base["finetune_epochs"] != EPOCHS
        or base["target_interval"] != 25
        or not base["unit_init"]
        or base["unit_guidance"]
    ):
        raise ValueError("Expected the J4 schedule")
    for name, weight in WEIGHTS.items():
        fit = pair["results"][name]
        if fit["config"] != dict(base, ae_consistency_weight=weight):
            raise ValueError("Only the AE consistency weight may change")
        if fit["refresh_epochs"] != list(range(0, EPOCHS, 25)):
            raise ValueError("Unexpected target refresh schedule")
        losses = fit["losses"]
        keys = {"finetune", "kl", "reconstruction"}
        if weight:
            keys.add("ae_consistency")
        if set(losses) != keys or any(len(v) != EPOCHS for v in losses.values()):
            raise ValueError("Incomplete loss history")
        expected = np.array(losses["reconstruction"]) + base["kl_weight"] * np.array(
            losses["kl"]
        )
        if weight:
            expected += weight * np.array(losses["ae_consistency"])
        if not np.allclose(losses["finetune"], expected, rtol=1e-6, atol=1e-6):
            raise ValueError("Recorded objective does not match its loss terms")
        row = {
            key: pair[key]
            for key in ("dataset", "dataset_sha256", "seed", "checkpoint_sha256")
        }
        row.update(
            variant=name,
            ae_consistency_weight=weight,
            epoch=EPOCHS,
            ae_drift=fit["ae_drift"],
        )
        for kind in ("raw", "l2"):
            row.update({f"{kind}_{m}": fit["scores"][kind][m] for m in METRICS})
        yield row


def summarize(rows, seeds):
    """Report scores, paired differences and wins on the same seed set."""
    for dataset in dict.fromkeys(row["dataset"] for row in rows):
        group = [r for r in rows if r["dataset"] == dataset]
        identity = {}
        for r in group:
            key = r["dataset_sha256"], r["checkpoint_sha256"]
            if identity.setdefault(r["seed"], key) != key:
                raise ValueError("Different graphs or checkpoints within a pair")
        for kind in ("raw", "l2"):
            control = {}
            for name in WEIGHTS:
                fits = [r for r in group if r["variant"] == name]
                scores = [
                    dict(
                        seed=r["seed"],
                        dataset_sha256=r["dataset_sha256"],
                        **{m: r[f"{kind}_{m}"] for m in METRICS},
                    )
                    for r in fits
                ]
                stats = aggregate_results(scores, expected_seeds=seeds)
                if not control:
                    control = {r["seed"]: r for r in fits}
                summary = dict(
                    dataset=dataset,
                    readout=kind,
                    variant=name,
                    seeds=len(fits),
                    mean_ae_drift=round(
                        float(np.mean([r["ae_drift"] for r in fits])), 6
                    ),
                )
                for metric, values in stats.items():
                    column = f"{kind}_{metric}"
                    gains = [r[column] - control[r["seed"]][column] for r in fits]
                    summary[f"{metric}_mean_pct"] = round(100 * values["mean"], 2)
                    summary[f"{metric}_std_pct"] = round(100 * values["std"], 2)
                    summary[f"{metric}_gain_pp"] = round(100 * np.mean(gains), 2)
                    summary[f"{metric}_wins"] = sum(g > 0 for g in gains)
                yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(
        args.datasets
    ):
        parser.error("Specify each dataset and seed only once")
    torch.set_num_threads(1)
    rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            if args.summarize_only:
                pair = json.loads(
                    (args.output / dataset / f"seed-{seed}.json").read_text()
                )
                if (pair["dataset"], pair["seed"]) != (dataset, seed):
                    raise ValueError("Unexpected dataset or seed")
            else:
                pair = run_pair(dataset, seed, args.output)
                print(f"Completed {dataset} seed {seed}", flush=True)
            rows.extend(paired_rows(pair))
    summary = list(summarize(rows, args.seeds))
    csv = args.csv or args.output / "dfcn_consistency.csv"
    with atomic_output(csv) as path:
        path.write_text(csv_text(rows))
    with atomic_output(csv.with_name(csv.stem + "_summary.csv")) as path:
        path.write_text(csv_text(summary))
    print(csv_text(summary))


if __name__ == "__main__":
    main()
