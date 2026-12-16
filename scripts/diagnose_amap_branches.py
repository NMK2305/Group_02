"""Trace AMAP PCA inputs through independent encoders and joint DFCN fusion."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from scripts import diagnose_preprocessing as inputs
from src.data import DATASETS, graph_pca_features, load_dataset
from src.data.download import atomic_output
from src.diagnostics import DEFAULT_OUTPUT, _digest, _scores
from src.evaluate import aggregate_results, evaluate_embeddings
from src.models.layers import propagate
from src.pretrain_diagnostics import _capture
from src.stopping import csv_text
from src.train import TrainConfig, graph_tensors, load_pretrained, train_dfcn

OUTPUT = DEFAULT_OUTPUT / "amap_branches"
VARIANTS = ("graph_pca", "pca")
STAGES = ("independent", "joint")


@torch.no_grad()
def capture(model, x, adj, stage):
    """Expose the two intermediates and matched local controls on CPU."""
    snapshot = _capture(model, x, adj, stage)
    vectors = snapshot["vectors"]
    ae, graph = vectors["ae"], vectors["igae"]
    alpha = snapshot["alpha"]
    mixed = model.fusion(ae, graph, adj, stage="mixed")
    local = model.fusion(ae, graph, adj, stage="local")
    balanced = alpha * normalize(ae, dim=1) + (1 - alpha) * normalize(graph, dim=1)
    vectors.update(
        mixed=mixed,
        local=local,
        ae_local=propagate(adj, ae),
        balanced_local=propagate(adj, balanced),
    )
    return snapshot


def trace(graph, features, config, seed, checkpoint, original):
    """Replay only the missing independent stage and load the saved joint model."""
    replay = train_dfcn(
        features,
        graph.adjacency,
        graph.spec.classes,
        seed=seed,
        config=replace(config, joint_epochs=0, finetune_epochs=0),
    )
    for branch in ("ae", "igae"):
        if replay.loss_history[branch] != original["losses"][branch]:
            raise ValueError(
                f"Independent {branch} losses differ from the original run"
            )
    # Initializing K-means centers in the short replay leaves both encoders
    # and the initial fusion parameters untouched. No center is used below.
    x, adj = graph_tensors(features, graph.adjacency)
    joint = load_pretrained(checkpoint)
    snapshots = {
        "independent": capture(replay.model, x, adj, "independent"),
        "joint": capture(joint, x, adj, "joint"),
    }
    scores = score_snapshots(snapshots, graph, seed, config.n_init)
    if scores["joint"]["fused"] != original["joint"]:
        raise ValueError("Joint fused scores differ from the original run")
    direct = evaluate_embeddings(
        features, graph.labels, graph.spec.classes, seed, n_init=config.n_init
    )
    if direct != original["input_scores"]:
        raise ValueError("Input scores differ from the original run")
    return scores


def score_snapshots(snapshots, graph, seed, n_init):
    scores = {}
    for stage, snapshot in snapshots.items():
        branch_scores = {
            name: _scores(z.numpy(), graph, seed, n_init)
            for name, z in snapshot["vectors"].items()
        }
        scores[stage] = dict(
            alpha=snapshot["alpha"], beta=snapshot["beta"], **branch_scores
        )
    return scores


def fresh_trial(seed, output):
    """Check the selected graph PCA readout on a new pretraining seed."""
    graph = load_dataset("amap", offline=True)
    features = graph_pca_features(graph.features, graph.adjacency, seed=seed)
    config = replace(inputs.schedule("amap"), finetune_epochs=0)
    folder = output / f"seed-{seed}"
    checkpoint = folder / "graph_pca.pt"
    snapshots = {}

    def observe(stage, model, x, adj):
        snapshots[stage] = capture(model, x, adj, stage)
        if stage == "joint":
            for name in ("mixed", "local"):
                z = model.encode(x, adj, fusion_stage=name).z
                torch.testing.assert_close(
                    z, snapshots[stage]["vectors"][name], rtol=0, atol=0
                )

    with atomic_output(checkpoint) as tmp:
        fit = train_dfcn(
            features,
            graph.adjacency,
            graph.spec.classes,
            seed=seed,
            config=config,
            pretrained_path=tmp,
            stage_observer=observe,
        )
    result = dict(
        dataset="amap",
        dataset_sha256=graph.spec.sha256,
        seed=seed,
        variant="graph_pca",
        checkpoint_sha256=_digest(checkpoint),
        config=asdict(config),
        losses=fit.loss_history,
        input_scores=evaluate_embeddings(
            features, graph.labels, graph.spec.classes, seed, n_init=config.n_init
        ),
        stages=score_snapshots(snapshots, graph, seed, config.n_init),
    )
    with atomic_output(folder / "graph_pca.json") as tmp:
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    return result


def run_trial(seed, variant, source=inputs.OUTPUT, output=OUTPUT):
    """Use only the selected preprocessing fit and write a separate diagnosis."""
    if variant not in VARIANTS:
        raise ValueError("Choose graph_pca or pca")
    folder = source / "amap" / f"seed-{seed}"
    checkpoint = folder / f"{variant}.pt"
    original = json.loads((folder / f"{variant}.json").read_text())
    list(inputs.observations(original, "amap", seed, variant))
    if _digest(checkpoint) != original["checkpoint_sha256"]:
        raise ValueError("Pretraining checkpoint digest mismatch")
    graph = load_dataset("amap", offline=True)
    features = graph_pca_features(
        graph.features,
        graph.adjacency,
        n_components=inputs.WIDTH,
        hops=inputs.HOPS[variant],
        seed=seed,
    )
    scores = trace(graph, features, inputs.schedule("amap"), seed, checkpoint, original)
    result = {
        k: original[k]
        for k in (
            "dataset",
            "dataset_sha256",
            "seed",
            "variant",
            "checkpoint_sha256",
            "config",
            "input_scores",
        )
    }
    result["stages"] = scores
    with atomic_output(output / f"seed-{seed}" / f"{variant}.json") as tmp:
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    return result


COMPONENTS = ("ae", "igae", "mixed", "local", "fused", "ae_local", "balanced_local")


def observations(trial):
    """Expand a verified fit into one row per component and readout."""
    identity = {
        k: trial[k]
        for k in ("dataset", "dataset_sha256", "variant", "seed", "checkpoint_sha256")
    }
    for stage in STAGES:
        point = trial["stages"][stage]
        for name in COMPONENTS:
            scores = point[name]
            for kind in ("raw", "l2"):
                yield dict(
                    **identity,
                    stage=stage,
                    component=name,
                    readout=kind,
                    alpha=point["alpha"],
                    beta=point["beta"],
                    norm_mean=scores["norm_mean"],
                    norm_std=scores["norm_std"],
                    input_acc=trial["input_scores"]["acc"],
                    **scores[kind],
                )


def summarize(rows, seeds):
    """Compare each representation with its own input and the independent stage."""
    groups = {}
    for row in rows:
        key = row["variant"], row["readout"], row["stage"], row["component"]
        groups.setdefault(key, []).append(row)
    for (variant, kind, stage, name), group in groups.items():
        stats = aggregate_results(group, expected_seeds=seeds)
        result = dict(
            variant=variant, readout=kind, stage=stage, component=name, seeds=len(group)
        )
        for key in ("alpha", "beta", "norm_mean"):
            result[key] = round(float(np.mean([r[key] for r in group])), 6)
        for metric, values in stats.items():
            for stat in ("mean", "std"):
                result[f"{metric}_{stat}_pct"] = round(100 * values[stat], 2)
        result["input_acc_mean_pct"] = round(
            100 * np.mean([r["input_acc"] for r in group]), 2
        )
        result["acc_minus_input_pp"] = round(
            100 * np.mean([r["acc"] - r["input_acc"] for r in group]), 2
        )
        result.update(acc_change_pp=None, acc_increases=None)
        if stage == "joint":
            initial = {r["seed"]: r for r in groups[variant, kind, "independent", name]}
            if any(
                r["checkpoint_sha256"] != initial[r["seed"]]["checkpoint_sha256"]
                for r in group
            ):
                raise ValueError("Different source checkpoints for paired observations")
            gains = [r["acc"] - initial[r["seed"]]["acc"] for r in group]
            result.update(
                acc_change_pp=round(100 * np.mean(gains), 2),
                acc_increases=sum(x > 0 for x in gains),
            )
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=inputs.OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Train new graph PCA seeds without KL instead of replaying saved fits",
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output or (OUTPUT / "fresh" if args.fresh else OUTPUT)
    args.seeds = args.seeds or (range(10, 20) if args.fresh else range(10))
    args.variants = args.variants or (("graph_pca",) if args.fresh else VARIANTS)
    if args.fresh and "pca" in args.variants:
        parser.error("Fresh validation uses graph PCA only")
    if any(len(set(items)) != len(items) for items in (args.seeds, args.variants)):
        parser.error("Supply each variant and seed only once")
    torch.set_num_threads(1)
    rows = []
    for variant in args.variants:
        for seed in args.seeds:
            if args.summarize_only:
                path = args.output / f"seed-{seed}" / f"{variant}.json"
                record = json.loads(path.read_text())
                if (record["dataset"], record["variant"], record["seed"]) != (
                    "amap",
                    variant,
                    seed,
                ):
                    raise ValueError("Unexpected trial identity")
                checkpoint = (
                    path.with_suffix(".pt")
                    if args.fresh
                    else args.source / "amap" / f"seed-{seed}" / f"{variant}.pt"
                )
                if _digest(checkpoint) != record["checkpoint_sha256"]:
                    raise ValueError("Unexpected source checkpoint")
            else:
                record = (
                    fresh_trial(seed, args.output)
                    if args.fresh
                    else run_trial(seed, variant, args.source, args.output)
                )
                print(f"Verified {variant} seed {seed}", flush=True)
            expected = inputs.schedule("amap")
            if args.fresh:
                expected = replace(expected, finetune_epochs=0)
            if (
                TrainConfig(**record["config"]) != expected
                or record["dataset_sha256"] != DATASETS["amap"].sha256
            ):
                raise ValueError("Unexpected schedule or graph")
            rows.extend(observations(record))
    summary = list(summarize(rows, args.seeds))
    path = args.csv or args.output / "dfcn_amap_branches.csv"
    with atomic_output(path) as tmp:
        tmp.write_text(csv_text(rows))
    with atomic_output(path.with_name(path.stem + "_summary.csv")) as tmp:
        tmp.write_text(csv_text(summary))
    print(csv_text(summary))


if __name__ == "__main__":
    main()
