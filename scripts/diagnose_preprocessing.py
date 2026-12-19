"""Compare graph smoothing and PCA before DFCN pretraining under J4."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.data import DATASETS, graph_pca_features, load_dataset, normalize_adjacency
from src.data.download import PROJECT, atomic_output
from src.diagnostics import DEFAULT_OUTPUT, PLAN, _digest, _scores, study_variants
from src.evaluate import aggregate_results, evaluate_embeddings
from src.metrics import METRICS
from src.stopping import csv_text
from src.train import TrainConfig, train_dfcn

OUTPUT = DEFAULT_OUTPUT / "preprocessing"
CONTROL = PROJECT / "results/summaries/dfcn_consistency.csv"
GRAPHS = ("dblp", "acm", "amap")
HOPS = {"pca": 0, "graph_pca": 2, "smooth": 2}
WIDTH = 20


def schedule(dataset):
    return TrainConfig(
        **PLAN["pretrain"],
        **study_variants(refresh_study=True)["J4"],
        lr=PLAN["learning_rates"][dataset],
        finetune_epochs=100,
    )


def run_trial(dataset, seed, variant, output=OUTPUT):
    """Train both encoders from scratch and score after training."""
    graph = load_dataset(dataset, offline=True)
    config = schedule(dataset)
    if variant == "smooth":
        walk = normalize_adjacency(graph.adjacency)
        features = walk @ (walk @ graph.features)
    else:
        features = graph_pca_features(
            graph.features,
            graph.adjacency,
            n_components=WIDTH,
            hops=HOPS[variant],
            seed=seed,
        )
    folder = output / dataset / f"seed-{seed}"
    checkpoint = folder / f"{variant}.pt"
    joint = {}

    def observe(stage, model, x, adj):
        if stage == "joint":
            joint["z"] = model.encode(x, adj).z.cpu().numpy().copy()

    with atomic_output(checkpoint) as tmp:
        fit = train_dfcn(
            features,
            graph.adjacency,
            graph.spec.classes,
            seed=seed,
            config=config,
            stage_observer=observe,
            pretrained_path=tmp,
        )
    result = dict(
        dataset=dataset,
        dataset_sha256=graph.spec.sha256,
        seed=seed,
        variant=variant,
        hops=HOPS[variant],
        config=asdict(config),
        architecture=fit.model.architecture,
        checkpoint_sha256=_digest(checkpoint),
        torch_threads=torch.get_num_threads(),
        losses=fit.loss_history,
        input_scores=evaluate_embeddings(
            features, graph.labels, graph.spec.classes, seed, n_init=config.n_init
        ),
        joint=_scores(joint["z"], graph, seed, config.n_init),
        final=_scores(fit.embedding, graph, seed, config.n_init),
    )
    with atomic_output(folder / f"{variant}.json") as tmp:
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    return result


def observations(trial, dataset, seed, variant):
    """Validate the scheduled fit and flatten its three evaluation stages."""
    cfg = schedule(dataset)
    width = DATASETS[dataset].features if variant == "smooth" else WIDTH
    if (
        trial["dataset"] != dataset
        or trial["dataset_sha256"] != DATASETS[dataset].sha256
        or trial["seed"] != seed
        or trial["variant"] != variant
        or trial["hops"] != HOPS[variant]
        or TrainConfig(**trial["config"]) != cfg
        or trial["architecture"]["input_dim"] != width
        or trial["architecture"]["latent_dim"] != WIDTH
        or trial["torch_threads"] != 1
    ):
        raise ValueError("Unexpected input, model or schedule for this trial")
    epochs = dict(
        ae=cfg.pretrain_epochs,
        igae=cfg.pretrain_epochs,
        joint=cfg.joint_epochs,
        finetune=cfg.finetune_epochs,
        reconstruction=cfg.finetune_epochs,
        kl=cfg.finetune_epochs,
    )
    if any(len(trial["losses"][key]) != count for key, count in epochs.items()):
        raise ValueError("Incomplete training history")
    identity = {
        key: trial[key]
        for key in ("dataset", "dataset_sha256", "seed", "variant", "checkpoint_sha256")
    }
    yield dict(**identity, stage="input", readout="raw", **trial["input_scores"])
    for stage in ("joint", "final"):
        for readout in ("raw", "l2"):
            yield dict(
                **identity, stage=stage, readout=readout, **trial[stage][readout]
            )


def controls(dataset, seeds, path=CONTROL):
    """Use only the unregularized J4 arm of the prior matched experiment."""
    with path.open() as file:
        for row in csv.DictReader(file):
            seed = int(row["seed"])
            if row["dataset"] != dataset or seed not in seeds or row["variant"] != "J4":
                continue
            if (
                row["dataset_sha256"] != DATASETS[dataset].sha256
                or int(row["epoch"]) != schedule(dataset).finetune_epochs
                or float(row["ae_consistency_weight"]) != 0
            ):
                raise ValueError("Unexpected raw J4 control")
            for kind in ("raw", "l2"):
                yield dict(
                    dataset=dataset,
                    dataset_sha256=row["dataset_sha256"],
                    seed=seed,
                    variant="original",
                    checkpoint_sha256=row["checkpoint_sha256"],
                    stage="final",
                    readout=kind,
                    **{m: float(row[f"{kind}_{m}"]) for m in METRICS},
                )


def summarize(rows, seeds):
    """Compare within-seed outcomes against the same readout of raw-input J4."""
    groups = {}
    for row in rows:
        key = row["dataset"], row["variant"], row["stage"], row["readout"]
        groups.setdefault(key, []).append(row)
    for (dataset, variant, stage, kind), group in groups.items():
        stats = aggregate_results(group, expected_seeds=seeds)
        summary = dict(
            dataset=dataset,
            variant=variant,
            stage=stage,
            readout=kind,
            seeds=len(group),
        )
        for metric, values in stats.items():
            for stat in ("mean", "std"):
                summary[f"{metric}_{stat}_pct"] = round(100 * values[stat], 2)
        for label, ref in (("j4", "original"), ("pca", "pca")):
            gain, wins = f"acc_gain_vs_{label}_pp", f"acc_wins_vs_{label}"
            summary[gain] = summary[wins] = None
            if ref == "original" and (stage != "final" or variant == "original"):
                continue
            if ref == "pca" and variant != "graph_pca":
                continue
            baseline = groups.get((dataset, ref, stage, kind))
            if baseline is None:
                continue
            paired = {r["seed"]: r["acc"] for r in baseline}
            if set(paired) != set(seeds):
                raise ValueError("Missing paired control")
            changes = [r["acc"] - paired[r["seed"]] for r in group]
            summary[gain] = round(100 * np.mean(changes), 2)
            summary[wins] = sum(d > 0 for d in changes)
        yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", choices=GRAPHS, nargs="+", default=GRAPHS)
    parser.add_argument(
        "--variants",
        choices=HOPS,
        nargs="+",
        help="Default: both PCA inputs on all graphs and unprojected smoothing on DBLP",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if any(
        len(set(items)) != len(items)
        for items in (args.datasets, args.variants or [], args.seeds)
    ):
        parser.error("Supply each dataset, variant and seed only once")
    torch.set_num_threads(1)
    rows = []
    for dataset in args.datasets:
        baseline = list(controls(dataset, args.seeds))
        if sorted(r["seed"] for r in baseline if r["readout"] == "raw") != sorted(
            args.seeds
        ):
            parser.error(f"Need one saved J4 control for every {dataset} seed")
        rows.extend(baseline)
        variants = args.variants or (
            tuple(HOPS) if dataset == "dblp" else ("pca", "graph_pca")
        )
        for seed in args.seeds:
            for variant in variants:
                if args.summarize_only:
                    folder = args.output / dataset / f"seed-{seed}"
                    result = json.loads((folder / f"{variant}.json").read_text())
                    if _digest(folder / f"{variant}.pt") != result["checkpoint_sha256"]:
                        raise ValueError("Pretraining checkpoint digest mismatch")
                else:
                    result = run_trial(dataset, seed, variant, args.output)
                    print(f"Completed {dataset} seed {seed} {variant}", flush=True)
                rows.extend(observations(result, dataset, seed, variant))
    summary = list(summarize(rows, args.seeds))
    path = args.csv or args.output / "dfcn_preprocessing.csv"
    with atomic_output(path) as tmp:
        tmp.write_text(csv_text(rows))
    with atomic_output(path.with_name(path.stem + "_summary.csv")) as tmp:
        tmp.write_text(csv_text(summary))
    print(csv_text(summary))


if __name__ == "__main__":
    main()
