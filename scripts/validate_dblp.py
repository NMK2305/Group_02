"""Compare revised DFCN fusion with J4 at a fixed DBLP endpoint."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from scripts.diagnose_revised_dblp import run
from src.data import DATASETS
from src.data.download import PROJECT, atomic_output
from src.diagnostics import (
    DEFAULT_OUTPUT,
    _digest,
    _scores,
    prepare_diagnostics,
    study_variants,
)
from src.evaluate import aggregate_results
from src.metrics import METRICS
from src.stopping import csv_text
from src.train import (
    fine_tune,
    graph_tensors,
    initialize_centers,
    load_pretrained,
    revised_dblp,
)

EPOCHS = 40
VARIANTS = ("node", "scalar", "J4")
SEEDS = tuple(range(10))
OUTPUT = DEFAULT_OUTPUT / "dblp_validation"
PILOT = 3


def j4(seed):
    """Replay the original 256-node schedule from its raw training checkpoint."""
    graph, base, path, meta = prepare_diagnostics("dblp", seed, offline=True)
    config = replace(
        base, finetune_epochs=EPOCHS, **study_variants(refresh_study=True)["J4"]
    )
    model = load_pretrained(path)
    x, adj = graph_tensors(graph.features, graph.adjacency)
    initialize_centers(model, x, adj, config, seed=seed)
    fine_tune(model, x, adj, config, seed=seed)
    model.eval()
    with torch.no_grad():
        scores = _scores(model.encode(x, adj).z.numpy(), graph, seed, config.n_init)
    return dict(
        dataset="dblp",
        dataset_sha256=graph.spec.sha256,
        seed=seed,
        device="cpu",
        normalization=config.normalization,
        fusion="scalar",
        checkpoint_sha256=meta["checkpoint_sha256"],
        kl=config.kl_mode,
        epoch=EPOCHS,
        **scores["raw"],
        l2_acc=scores["l2"]["acc"],
    )


def trial(variant, seed, output):
    """Publish one complete seed atomically so an interrupted study can resume."""
    folder = output / variant
    path = folder / f"seed-{seed}" / "scores.csv"
    if path.exists():
        read_trial(variant, seed, output)
        return
    if variant == "J4":
        rows = [j4(seed)]
    else:
        rows = list(
            run(
                seed,
                folder,
                epochs=EPOCHS,
                normalization="symmetric",
                fusions=(variant,),
                kl_modes=("branches",),
            )
        )
    with atomic_output(path) as tmp:
        tmp.write_text(csv_text(rows))
    print(f"Completed {variant} seed {seed} ACC {rows[-1]['acc']:.4f}", flush=True)


def normalized_acc(row):
    """Validate the secondary metric, which aggregate_results does not cover."""
    value = row["l2_acc"]
    if not 0 <= value <= 1:
        raise ValueError("Invalid normalized ACC")
    return value


def read_trial(variant, seed, output):
    """Validate the graph, checkpoint and endpoint before accepting cached scores."""
    folder = output / variant / f"seed-{seed}"
    spec = DATASETS["dblp"]
    with (folder / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if variant == "J4":
        path = PROJECT / "checkpoints" / f"dblp-{spec.sha256[:12]}-raw-b256-{seed}.pt"
        expected = [(EPOCHS, "mixture")]
    else:
        path = folder / f"{variant}.pt"
        expected = [(0, "none"), (EPOCHS, "branches")]
    digest = _digest(path)
    if [(int(r["epoch"]), r["kl"]) for r in rows] != expected:
        raise ValueError(f"Incomplete trial in {folder}")
    for r in rows:
        if (
            r["dataset"] != "dblp"
            or r["dataset_sha256"] != spec.sha256
            or int(r["seed"]) != seed
            or r["checkpoint_sha256"] != digest
            or r["device"] != "cpu"
            or r["normalization"] != "symmetric"
            or r["fusion"] != ("node" if variant == "node" else "scalar")
        ):
            raise ValueError(f"Unexpected trial identity in {folder}")
        r.update(seed=seed, epoch=int(r["epoch"]), variant=variant)
        for metric in (*METRICS, "l2_acc"):
            r[metric] = float(r[metric])
        normalized_acc(r)
        aggregate_results([r])
    if variant != "J4":
        record = json.loads(path.with_suffix(".json").read_text())
        cfg, options = revised_dblp(spec.nodes, node_fusion=variant == "node")
        pre = replace(cfg, finetune_epochs=0, normalization="symmetric")
        trial_record = record["trials"]["branches"]
        architecture = record["architecture"]
        # JSON converts tuples of hidden widths into lists.
        expected = json.loads(json.dumps(options))
        if (
            record["checkpoint_sha256"] != digest
            or record["seed"] != seed
            or record["dataset_sha256"] != spec.sha256
            or record["pca"] != dict(n_components=50, svd_solver="full", whiten=False)
            or any(architecture[key] != value for key, value in expected.items())
            or architecture["input_dim"] != 50
            or architecture["latent_dim"] != 20
            or record["pretrain"] != asdict(pre)
            or len(record["losses"]["joint"]) != pre.joint_epochs
            or trial_record["config"] != asdict(replace(pre, finetune_epochs=EPOCHS))
            or len(trial_record["losses"]["finetune"]) != EPOCHS
        ):
            raise ValueError(f"Unexpected training settings in {folder}")
    return rows


def summarize(endpoints, *, epochs=EPOCHS):
    """Report population SD and seed-paired gains, with and without pilot seed 3."""
    endpoints = list(endpoints)
    if any(r["epoch"] != epochs or r["variant"] not in VARIANTS for r in endpoints):
        raise ValueError("Expected fixed DBLP endpoints")
    for group, seeds in (
        ("all", SEEDS),
        ("without_pilot", tuple(s for s in SEEDS if s != PILOT)),
    ):
        records = {}
        acc = {}
        for variant in VARIANTS:
            rows = sorted(
                (
                    r
                    for r in endpoints
                    if r["variant"] == variant
                    and (group == "all" or r["seed"] != PILOT)
                ),
                key=lambda r: r["seed"],
            )
            stats = aggregate_results(rows, expected_seeds=seeds)
            acc[variant] = np.array([r["acc"] for r in rows])
            l2 = np.array([normalized_acc(r) for r in rows])
            records[variant] = dict(
                group=group,
                variant=variant,
                seeds=len(seeds),
                **{
                    f"{m}_{key}_pct": round(100 * stats[m][key], 2)
                    for m in METRICS
                    for key in ("mean", "std")
                },
                l2_acc_mean_pct=round(100 * l2.mean(), 2),
                l2_acc_std_pct=round(100 * l2.std(), 2),
            )
        for variant, row in records.items():
            for ref in ("J4", "scalar"):
                delta = acc[variant] - acc[ref]
                row[f"acc_vs_{ref}_pp"] = round(100 * delta.mean(), 2)
                row[f"wins_vs_{ref}"] = int((delta > 0).sum())
            yield row


def paired_rows(seed, output):
    """Check that the two revised models started from the same independent fits."""
    independent = []
    for variant in ("node", "scalar"):
        path = output / variant / f"seed-{seed}" / f"{variant}.json"
        losses = json.loads(path.read_text())["losses"]
        independent.append((losses["ae"], losses["igae"]))
    if independent[0] != independent[1]:
        raise ValueError(f"Unmatched pretraining histories for seed {seed}")
    return [r for variant in VARIANTS for r in read_trial(variant, seed, output)]


def export(output):
    """Write both reports only after verifying all ten complete seed triples."""
    rows = [r for seed in SEEDS for r in paired_rows(seed, output)]
    summary = list(summarize([r for r in rows if r["epoch"] == EPOCHS]))
    for name, data in (
        ("dfcn_dblp_validation", rows),
        ("dfcn_dblp_validation_summary", summary),
    ):
        with atomic_output(output / f"{name}.csv") as tmp:
            tmp.write_text(csv_text(data))
    print(csv_text(summary))


def main():
    """Run a resumable subset or summarize the entire fixed study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summarize_only:
        export(args.output)
        return
    for seed in args.seeds:
        for variant in args.variants:
            trial(variant, seed, args.output)
    if set(args.variants) == set(VARIANTS) and set(args.seeds) == set(SEEDS):
        export(args.output)


if __name__ == "__main__":
    main()
