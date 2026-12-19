"""Replay the DBLP validation from joint checkpoints through 100 updates."""

import argparse
import csv
import json
import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import torch
from sklearn.decomposition import PCA

from scripts import validate_dblp as pilot
from src.data import load_dataset
from src.data.download import PROJECT, atomic_output
from src.diagnostics import _scores
from src.evaluate import aggregate_results
from src.metrics import METRICS
from src.stopping import csv_text
from src.train import fine_tune, graph_tensors, load_pretrained, revised_dblp

EPOCHS = 100


@cache
def inputs():
    """Prepare the shared DBLP tensors once, only if a trial needs training."""
    graph = load_dataset("dblp", offline=True)
    features = PCA(50, svd_solver="full").fit_transform(
        graph.features.toarray().astype("float64")
    )
    x, adj = graph_tensors(features, graph.adjacency, normalization="symmetric")
    return graph, x, adj


def replay(variant, seed, root):
    """Replay from the joint checkpoint and compare each loss over epochs 1–40."""
    _, short = pilot.read_trial(variant, seed, root)
    folder = root / variant / f"seed-{seed}"
    path = folder / f"{variant}.pt"
    previous = json.loads(path.with_suffix(".json").read_text())["trials"]["branches"][
        "losses"
    ]
    dest = folder / f"epoch{EPOCHS}.json"
    cached = dest.exists()
    if cached:
        result = json.loads(dest.read_text())
    else:
        graph, x, adj = inputs()
        model = load_pretrained(path)
        base, _ = revised_dblp(len(x), node_fusion=variant == "node")
        config = replace(base, normalization="symmetric", finetune_epochs=EPOCHS)
        history = fine_tune(model, x, adj, config, seed=seed)
        model.eval()
        with torch.no_grad():
            scores = _scores(model.encode(x, adj).z.numpy(), graph, seed, config.n_init)
        row = dict(short, epoch=EPOCHS, **scores["raw"], l2_acc=scores["l2"]["acc"])
        result = dict(row=row, losses=history)
    row = result["row"]
    if (
        any(row[k] != short[k] for k in short if k not in (*METRICS, "l2_acc", "epoch"))
        or row["epoch"] != EPOCHS
    ):
        raise ValueError(f"Mismatched replay for {variant} seed {seed}")
    pilot.normalized_acc(row)
    aggregate_results([row])
    if previous.keys() != result["losses"].keys():
        raise ValueError(f"Mismatched loss terms for {variant} seed {seed}")
    for key, values in previous.items():
        losses = result["losses"][key]
        if (
            len(losses) != EPOCHS
            or not all(map(math.isfinite, losses))
            or losses[: pilot.EPOCHS] != values
        ):
            raise ValueError(f"Invalid loss history for {variant} seed {seed}: {key}")
    if not cached:
        with atomic_output(dest) as tmp:
            tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    print(
        f"{variant} seed {seed} ACC {short['acc']:.4f} -> {row['acc']:.4f}", flush=True
    )
    return row


def archived_j4(short, archive):
    """Require a fixed epoch-100 J4 score from the same raw checkpoint."""
    matches = [
        r
        for r in archive
        if r["dataset"] == "dblp"
        and r["mode"] == "pilot"
        and int(r["seed"]) == short["seed"]
        and r["strategy"] == "fixed_short"
    ]
    if (
        len(matches) != 1
        or int(matches[0]["selected"]) != EPOCHS
        or matches[0]["checkpoint_sha256"] != short["checkpoint_sha256"]
    ):
        raise ValueError(f"Missing matching J4 control for seed {short['seed']}")
    r = matches[0]
    return dict(
        short,
        epoch=EPOCHS,
        l2_acc=float(r["l2_acc"]),
        **{m: float(r[f"raw_{m}"]) for m in METRICS},
    )


def export(root, rows):
    """Compare archived J4 and the revised models on the same ten seeds."""
    with (PROJECT / "results/summaries/dfcn_stopping.csv").open() as f:
        archive = list(csv.DictReader(f))
    for seed in pilot.SEEDS:
        short = pilot.paired_rows(seed, root)
        rows.append(
            archived_j4(next(r for r in short if r["variant"] == "J4"), archive)
        )
    rows.sort(key=lambda r: (r["seed"], r["variant"]))
    summary = list(pilot.summarize(rows, epochs=EPOCHS))
    for suffix, data in (("", rows), ("_summary", summary)):
        with atomic_output(root / f"dfcn_dblp_100{suffix}.csv") as tmp:
            tmp.write_text(csv_text(data))
    print(csv_text(summary))


def main():
    """Extend selected runs and export a summary once all seeds are requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=pilot.OUTPUT)
    parser.add_argument(
        "--variants", nargs="+", choices=("node", "scalar"), default=["node", "scalar"]
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=pilot.SEEDS, default=pilot.SEEDS
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(
        args.variants
    ):
        parser.error("Provide distinct seeds and variants")
    torch.set_num_threads(1)
    rows = []
    for seed in args.seeds:
        for variant in args.variants:
            rows.append(replay(variant, seed, args.root))
    if set(args.seeds) == set(pilot.SEEDS) and len(args.variants) == 2:
        export(args.root, rows)


if __name__ == "__main__":
    main()
