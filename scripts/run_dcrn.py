"""Run paired DCRN experiments from clean, jointly pretrained DFCN centers."""

import argparse
import ast
import hashlib
import json
import math
import os
import subprocess
import shutil
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import torch
from sklearn.decomposition import PCA

from scripts import validate_dblp
from src.data import DATASETS, load_dataset
from src.data.download import PROJECT, atomic_output
from src.dcrn_gradients import gradient_snapshot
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


def branch_weights(dataset):
    """Branch-level sample and feature coefficients from the authors' release."""
    return (
        (0.01, 10.0, 0.5, 0.5) if dataset in {"dblp", "acm"} else (0.1, 5.0, 1.0, 1.0)
    )


def features_for(graph):
    """Return the model input for one graph, as in the authors' preprocessing.

    Args:
        graph: Loaded dataset.

    Returns:
        Dense float array: DBLP is projected to 50 dimensions with full-SVD PCA;
        every other dataset keeps its loader attributes.
    """
    features = graph.features.toarray()
    if graph.spec.name == "dblp":
        features = PCA(50, svd_solver="full").fit_transform(features.astype("float64"))
    return features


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


WANDB_PROJECT = "dcrn-reproduction"
WANDB_ENTITY = None


def log_run(record, *, online=False):
    """Log this completed model's history and scores and return its W&B run ID."""
    import wandb

    project = os.environ.get("WANDB_PROJECT", "").strip() or WANDB_PROJECT
    entity = (
        os.environ.get("WANDB_ENTITY", "").strip() or WANDB_ENTITY if online else None
    )
    snapshots = {g["epoch"]: g for g in record["gradients"]}
    with wandb.init(
        project=project,
        entity=entity,
        group=record.get("experiment", "dcrn-integration"),
        name=(
            f"{record['dataset']}-{record.get('experiment', record['variant'])}-"
            f"{record['seed']}-{record['correlation_mode']}-{record['propagation_mode']}"
            f"-gamma-{record['gamma']}"
        ),
        mode="online" if online else "offline",
        save_code=False,
        config={
            k: v
            for k, v in record.items()
            if k not in ("losses", "scores", "gradients")
        },
    ) as run:
        for i in range(record["config"]["epochs"]):
            metrics = {f"loss/{k}": v[i] for k, v in record["losses"].items()}
            for k, value in snapshots.get(i + 1, {}).items():
                if k != "epoch" and value is not None:
                    metrics[f"gradient/{k}"] = value
            run.log(metrics, step=i + 1)
        run.summary.update(record["scores"])
        return run.id


def parse_args(argv=None, *, resume=False):
    """Validate the requested graph, checkpoint source, and experiment scope."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default="dblp")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["Baseline-P-D"])
    p.add_argument("--fusion", choices=("node", "scalar"), default="node")
    p.add_argument("--propagation-mode", choices=("fused", "layers"), default="fused")
    p.add_argument("--correlation-mode", choices=("fused", "branches"), default="fused")
    p.add_argument("--kl-mode", choices=("mixture", "branches"), default="mixture")
    p.add_argument(
        "--feature-weighting", choices=("expanded", "balanced"), default="expanded"
    )
    p.add_argument(
        "--edge-mode", choices=("similarity", "random"), default="similarity"
    )
    p.add_argument("--edge-drop", type=float, default=0.1)
    p.add_argument(
        "--gamma",
        type=float,
        nargs="+",
        default=[DCRNConfig().gamma],
        help="Propagation weights sharing one checkpoint per seed",
    )
    p.add_argument(
        "--gradient-epochs",
        type=int,
        nargs="+",
        default=[],
        help="Record pre-update gradient norms at these epochs",
    )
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
    args = p.parse_args(argv)
    if len(set(args.gamma)) != len(args.gamma) or any(
        g < 0 or not math.isfinite(g) for g in args.gamma
    ):
        p.error("Provide distinct finite nonnegative gamma values")
    if len(args.gamma) > 1 and any(
        "propagation" not in VARIANTS[v] for v in args.variants
    ):
        p.error("Gamma sweeps require variants with propagation")
    if any(
        not 1 <= e <= (1 if args.smoke else args.epochs) for e in args.gradient_epochs
    ):
        p.error("Gradient epochs must be within the training schedule")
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
    if (
        not resume
        and args.output.exists()
        and (not args.output.is_dir() or any(args.output.iterdir()))
    ):
        p.error("Use an empty output directory to preserve previous results")
    return args


# Byte fingerprint of src/ when the formal results were produced. Every saved
# result records it, so it stays the label of this code version.
LEGACY_SOURCE = "0748aa88c69f3c90013a911b2b9f3f9afdaf20e5273ea572bd0132f50a23adf3"
# code_digest() of the same src/: it ignores docstrings, blank lines, trailing
# spaces and line endings, so documenting the code keeps LEGACY_SOURCE valid.
CODE_SOURCE = "50e9a73e92aa46e8830c322c2b4ce817bc49a62f8b49a9436311db5b936689c4"


def strip_docstrings(source: bytes) -> bytes:
    """Return Python source without docstrings, blank lines or trailing spaces.

    Args:
        source: Contents of one ``.py`` file, with LF or CRLF line endings.

    Returns:
        LF-joined lines of the remaining code. Comments and every statement
        other than module, class and function docstrings are kept.
    """
    source = source.replace(b"\r\n", b"\n")
    lines = source.split(b"\n")
    spans = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                spans.append((first.lineno, first.col_offset, first.end_lineno, first.end_col_offset))
    # ast offsets are UTF-8 byte columns; cut from the end so earlier spans stay valid.
    for start, col, end, end_col in sorted(spans, reverse=True):
        lines[start - 1:end] = [lines[start - 1][:col] + lines[end - 1][end_col:]]
    return b"\n".join(line.rstrip() for line in lines if line.strip()) + b"\n"


def code_digest():
    """Fingerprint src/ while ignoring docstrings and layout.

    Returns:
        SHA-256 hex digest over each file's relative path and the SHA-256 of
        ``strip_docstrings`` applied to its contents, in sorted path order.
    """
    digest = hashlib.sha256()
    for path in sorted((PROJECT / "src").rglob("*.py")):
        digest.update(path.relative_to(PROJECT).as_posix().encode())
        digest.update(hashlib.sha256(strip_docstrings(path.read_bytes())).digest())
    return digest.hexdigest()


def source_digest():
    """Identify the training and scoring code in src/, even before a commit.

    Returns:
        ``LEGACY_SOURCE`` when src/ matches the frozen code apart from
        docstrings and layout, so earlier results stay valid; otherwise the
        new ``code_digest()``, which every frozen-code check then rejects.
    """
    code = code_digest()
    return LEGACY_SOURCE if code == CODE_SOURCE else code


def main():
    """Run the paper schedule or a short check and export per-seed scores."""
    run(parse_args())


def run(args, *, checkpoint=None, experiment=None):
    """Allow the formal suite to supply its verified joint checkpoint."""
    if checkpoint is not None and len(args.seeds) != 1:
        raise ValueError("A shared checkpoint requires exactly one seed")
    config = DCRNConfig(
        epochs=1 if args.smoke else args.epochs,
        lr=LEARNING_RATES[args.dataset],
        alpha=0.1 if args.dataset == "pubmed" else 0.2,
        kl_mode=args.kl_mode,
        propagation_mode=args.propagation_mode,
        branch_weights=branch_weights(args.dataset)
        if args.correlation_mode == "branches"
        else None,
        edge_drop=args.edge_drop,
        edge_mode=args.edge_mode,
        readout_k=args.readout_k,
        feature_weighting=args.feature_weighting,
    )
    torch.set_num_threads(1)
    graph = load_dataset(args.dataset, offline=True)
    features = features_for(graph)
    git = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True
        )
        if shutil.which("git")
        else None
    )
    source_sha256 = source_digest()
    snapshot = PROJECT / "snapshot.json"
    git_head = git.stdout.strip() if git else ""
    if snapshot.exists():
        manifest = json.loads(snapshot.read_text())
        if manifest["source_sha256"] != source_sha256:
            raise ValueError("Packaged training code differs from the snapshot")
        git_head = manifest["git_head"]
    rows = []
    for seed in args.seeds:
        path = checkpoint or prepare(graph, features, seed, args)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        digest = _digest(path)
        for variant, gamma in product(args.variants, args.gamma):
            cfg = replace(config, variant=variant, gamma=gamma)
            snapshots = []

            def observe(epoch, terms):
                if epoch in args.gradient_epochs:
                    snapshots.append(
                        dict(epoch=epoch, **gradient_snapshot(model, terms, cfg))
                    )

            model = load_pretrained(path, device=args.device)

            evaluation = None
            if args.dataset == "wiki":
                from scripts.wiki_evaluation import WikiEvaluation

                evaluation = WikiEvaluation(model, features, graph, cfg, seed)

            def progress(epoch, losses):
                if evaluation is not None:
                    evaluation.observe(epoch)
                if epoch == 1 or epoch % 25 == 0:
                    print(
                        f"{variant} gamma {gamma} seed {seed} epoch {epoch} loss {losses['total']:.6f}",
                        flush=True,
                    )

            fit = train_dcrn(
                model,
                features,
                graph.adjacency,
                seed=seed,
                config=cfg,
                on_epoch=progress,
                on_terms=observe if args.gradient_epochs else None,
            )
            scores = evaluate_embeddings(
                fit.embedding, graph.labels, graph.spec.classes, seed
            )
            identity = dict(
                dataset=args.dataset,
                dataset_sha256=graph.spec.sha256,
                seed=seed,
                variant=variant,
                gamma=gamma,
                fusion=args.fusion,
                checkpoint_sha256=digest,
                device=args.device,
                epoch=cfg.epochs,
                kl_mode=cfg.kl_mode,
                propagation_mode=cfg.propagation_mode,
                correlation_mode=args.correlation_mode,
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
                git_head=git_head,
                source_sha256=source_sha256,
                torch_version=str(torch.__version__),
                scores=scores,
                losses=fit.loss_history,
                gradients=snapshots,
            )
            if evaluation is not None:
                if any(
                    evaluation.history[-1][k] != value for k, value in scores.items()
                ):
                    raise ValueError(
                        "Wiki final evaluation differs from the training endpoint"
                    )
                record.update(internal=evaluation.internal, history=evaluation.history)
            if experiment:
                record["experiment"] = experiment
            folder = args.output / f"seed-{seed}"
            if len(args.gamma) > 1:
                folder /= f"gamma-{gamma}"
            report = folder / f"{experiment or variant}.json"
            try:
                if args.wandb_offline:
                    record["wandb_id"] = log_run(record)
            finally:
                # Preserve the full trial even when the optional logger fails.
                with atomic_output(report) as tmp:
                    tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
            if experiment:
                print(experiment, seed, scores, flush=True)
                continue
            rows.append(dict(**identity, **scores, wandb_id=record.get("wandb_id")))
            with atomic_output(args.output / "scores.csv") as tmp:
                tmp.write_text(csv_text(rows))
            print(variant, seed, scores, flush=True)


if __name__ == "__main__":
    main()
