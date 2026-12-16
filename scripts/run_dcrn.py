"""Run paired DCRN experiments from clean, jointly pretrained DFCN centers."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import torch
from sklearn.decomposition import PCA

from scripts import validate_dblp
from src.data import DATASETS, load_dataset
from src.data.download import PROJECT, atomic_output
from src.diagnostics import _digest
from src.evaluate import evaluate_embeddings
from src.stopping import csv_text
from src.train import load_pretrained, revised_dblp, train_dfcn
from src.train_dcrn import VARIANTS, DCRNConfig, train_dcrn

LEARNING_RATES = {
    "dblp": 1e-4,
    "acm": 5e-5,
    "cite": 1e-5,
    "amap": 1e-3,
    "pubmed": 1e-5,
    "corafull": 1e-5,
    "wiki": 1e-4,
}


def prepare(graph, features, seed, args):
    """Return one joint checkpoint per seed, shared by all requested variants."""
    if args.validated_dblp:
        validate_dblp.read_trial(args.fusion, seed, validate_dblp.OUTPUT)
        return validate_dblp.OUTPUT / args.fusion / f"seed-{seed}" / f"{args.fusion}.pt"
    path = args.output / f"seed-{seed}" / "joint.pt"
    base, options = revised_dblp(len(features), node_fusion=args.fusion == "node")
    config = replace(base, normalization="symmetric", finetune_epochs=0)
    if args.smoke:
        config = replace(config, pretrain_epochs=1, joint_epochs=1)
    with atomic_output(path) as tmp:
        train_dfcn(
            features,
            graph.adjacency,
            graph.spec.classes,
            seed=seed,
            config=config,
            model_kwargs=options,
            device=args.device,
            pretrained_path=tmp,
        )
    return path


def log_offline(record):
    """Record epoch losses, configuration and fixed endpoint scores locally."""
    import wandb

    with wandb.init(
        project="dcrn-reproduction",
        group="dcrn-integration",
        name=f"{record['dataset']}-{record['variant']}-{record['seed']}",
        mode="offline",
        save_code=False,
        config={k: v for k, v in record.items() if k not in ("losses", "scores")},
    ) as run:
        for i in range(record["config"]["epochs"]):
            run.log(
                {f"loss/{k}": v[i] for k, v in record["losses"].items()}, step=i + 1
            )
        run.summary.update(record["scores"])
        return run.id


def parse_args():
    """Validate the requested graph, checkpoint source, and experiment scope."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default="dblp")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["Baseline-P-D"])
    p.add_argument("--fusion", choices=("node", "scalar"), default="node")
    p.add_argument("--kl-mode", choices=("mixture", "branches"), default="mixture")
    p.add_argument(
        "--feature-weighting", choices=("expanded", "balanced"), default="expanded"
    )
    p.add_argument(
        "--edge-mode", choices=("similarity", "random"), default="similarity"
    )
    p.add_argument("--edge-drop", type=float, default=0.1)
    p.add_argument("--readout-k", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--output", type=Path, required=True, help="New directory for this run"
    )
    p.add_argument("--wandb-offline", action="store_true")
    p.add_argument(
        "--validated-dblp",
        action="store_true",
        help="Use local verified epoch-0 DBLP checkpoints",
    )
    schedule = p.add_mutually_exclusive_group()
    schedule.add_argument("--smoke", action="store_true", help="One epoch per stage")
    schedule.add_argument("--epochs", type=int, default=400)
    args = p.parse_args()
    if args.validated_dblp and (
        args.dataset != "dblp"
        or args.smoke
        or not set(args.seeds) <= set(validate_dblp.SEEDS)
    ):
        p.error("Verified checkpoints require DBLP seeds 0–9 and a non-smoke schedule")
    if len(set(args.variants)) != len(args.variants) or len(set(args.seeds)) != len(
        args.seeds
    ):
        p.error("Provide unique variants and seeds")
    if any(not 0 <= s < 2**32 for s in args.seeds):
        p.error("Seeds must be unsigned 32-bit integers")
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        p.error("Use an empty output directory to preserve previous results")
    return args


def source_digest():
    """Fingerprint the local training and scoring code even before a commit."""
    digest = hashlib.sha256()
    for path in sorted((PROJECT / "src").rglob("*.py")):
        digest.update(path.relative_to(PROJECT).as_posix().encode())
        digest.update(bytes.fromhex(_digest(path)))
    return digest.hexdigest()


def main():
    """Run the paper schedule or a short check and export per-seed scores."""
    args = parse_args()
    config = DCRNConfig(
        epochs=1 if args.smoke else args.epochs,
        lr=LEARNING_RATES[args.dataset],
        alpha=0.1 if args.dataset == "pubmed" else 0.2,
        kl_mode=args.kl_mode,
        edge_drop=args.edge_drop,
        edge_mode=args.edge_mode,
        readout_k=args.readout_k,
        feature_weighting=args.feature_weighting,
    )
    torch.set_num_threads(1)
    graph = load_dataset(args.dataset, offline=True)
    features = graph.features.toarray()
    if args.dataset == "dblp":
        features = PCA(50, svd_solver="full").fit_transform(features.astype("float64"))
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True
    )
    source_sha256 = source_digest()
    rows = []
    for seed in args.seeds:
        path = prepare(graph, features, seed, args)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        digest = _digest(path)
        for variant in args.variants:
            cfg = replace(config, variant=variant)
            model = load_pretrained(path, device=args.device)

            def progress(epoch, losses):
                if epoch == 1 or epoch % 25 == 0:
                    print(
                        f"{variant} seed {seed} epoch {epoch} loss {losses['total']:.6f}",
                        flush=True,
                    )

            fit = train_dcrn(
                model,
                features,
                graph.adjacency,
                seed=seed,
                config=cfg,
                on_epoch=progress,
            )
            scores = evaluate_embeddings(
                fit.embedding, graph.labels, graph.spec.classes, seed
            )
            identity = dict(
                dataset=args.dataset,
                dataset_sha256=graph.spec.sha256,
                seed=seed,
                variant=variant,
                fusion=args.fusion,
                checkpoint_sha256=digest,
                device=args.device,
                epoch=cfg.epochs,
                kl_mode=cfg.kl_mode,
                feature_weighting=cfg.feature_weighting,
                edge_mode=cfg.edge_mode,
                edge_drop=cfg.edge_drop,
                readout_k=cfg.readout_k or graph.spec.classes,
                preprocessing="pca50-full" if args.dataset == "dblp" else "raw",
                smoke=args.smoke,
            )
            record = dict(
                **identity,
                config=asdict(cfg),
                pretraining=saved["config"],
                architecture=model.architecture,
                git_head=git.stdout.strip(),
                source_sha256=source_sha256,
                torch_version=str(torch.__version__),
                scores=scores,
                losses=fit.loss_history,
            )
            report = args.output / f"seed-{seed}" / f"{variant}.json"
            try:
                if args.wandb_offline:
                    record["wandb_id"] = log_offline(record)
            finally:
                # Preserve the full trial even when the optional logger fails.
                with atomic_output(report) as tmp:
                    tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
            rows.append(dict(**identity, **scores, wandb_id=record.get("wandb_id")))
            with atomic_output(args.output / "scores.csv") as tmp:
                tmp.write_text(csv_text(rows))
            print(variant, seed, scores, flush=True)


if __name__ == "__main__":
    main()
