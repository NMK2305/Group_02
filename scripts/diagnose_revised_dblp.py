"""Compare fusion and KL choices on paired, independently trained DBLP checkpoints."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from sklearn.decomposition import PCA

from src.data import load_dataset
from src.data.download import atomic_output
from src.diagnostics import DEFAULT_OUTPUT, _digest, _scores
from src.stopping import csv_text
from src.train import (
    fine_tune,
    graph_tensors,
    load_pretrained,
    revised_dblp,
    train_dfcn,
)


def run(
    seed,
    output,
    epochs=100,
    device="cpu",
    *,
    normalization="row",
    fusions=("node", "scalar"),
    kl_modes=("branches", "mixture"),
):
    """Fit selected fusion variants, then replay each checkpoint with the requested KL losses."""
    graph = load_dataset("dblp", offline=True)
    features = PCA(50, svd_solver="full").fit_transform(
        graph.features.toarray().astype("float64")
    )
    folder = output / f"seed-{seed}"

    for fusion in fusions:
        base, options = revised_dblp(len(features), node_fusion=fusion == "node")
        base = replace(base, finetune_epochs=0, normalization=normalization)
        checkpoint = folder / f"{fusion}.pt"
        with atomic_output(checkpoint) as tmp:
            fit = train_dfcn(
                features,
                graph.adjacency,
                graph.spec.classes,
                seed=seed,
                config=base,
                model_kwargs=options,
                device=device,
                pretrained_path=tmp,
            )
        identity = dict(
            dataset="dblp",
            dataset_sha256=graph.spec.sha256,
            seed=seed,
            device=device,
            normalization=normalization,
            fusion=fusion,
            checkpoint_sha256=_digest(checkpoint),
        )
        history = dict(
            **identity,
            pca=dict(n_components=50, svd_solver="full", whiten=False),
            architecture=fit.model.architecture,
            pretrain=asdict(base),
            losses=fit.loss_history,
            trials={},
        )
        x, adj = graph_tensors(
            features, graph.adjacency, normalization=base.normalization, device=device
        )

        def score(z, mode, epoch):
            scores = _scores(z, graph, seed, base.n_init)
            print(
                f"{fusion} seed {seed} {mode} epoch {epoch} ACC {scores['raw']['acc']:.4f}",
                flush=True,
            )
            return dict(
                **identity,
                kl=mode,
                epoch=epoch,
                **scores["raw"],
                l2_acc=scores["l2"]["acc"],
            )

        yield score(fit.embedding, "none", 0)
        for mode in kl_modes:
            model = load_pretrained(checkpoint, device=device)
            config = replace(base, kl_mode=mode, finetune_epochs=epochs)
            losses = fine_tune(model, x, adj, config, seed=seed)
            history["trials"][mode] = dict(config=asdict(config), losses=losses)
            model.eval()
            with torch.no_grad():
                z = model.encode(x, adj).z.cpu().numpy()
            yield score(z, mode, epochs)
        with atomic_output(checkpoint.with_suffix(".json")) as tmp:
            tmp.write_text(json.dumps(history, allow_nan=False) + "\n")


def main():
    """Save raw and normalized scores from fixed endpoints, without label selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--normalization", choices=("row", "symmetric"), default="row")
    parser.add_argument(
        "--fusion", choices=("node", "scalar"), nargs="+", default=["node", "scalar"]
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "revised_dblp")
    args = parser.parse_args()
    if (
        args.epochs < 1
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.fusion)) != len(args.fusion)
    ):
        parser.error("Use positive epochs, distinct seeds and distinct fusion variants")
    torch.set_num_threads(1)
    folder = args.output / f"{args.normalization}-epoch{args.epochs}"
    rows = [
        row
        for seed in args.seeds
        for row in run(
            seed,
            folder,
            args.epochs,
            args.device,
            normalization=args.normalization,
            fusions=args.fusion,
        )
    ]
    with atomic_output(folder / "scores.csv") as tmp:
        tmp.write_text(csv_text(rows))


if __name__ == "__main__":
    main()
