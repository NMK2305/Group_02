"""Paired DFCN fine-tuning diagnostics from one fixed initialization per seed."""

import csv
import hashlib
import io
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.preprocessing import normalize

from .data import DATASETS, load_dataset
from .data.download import PROJECT, atomic_output
from .evaluate import evaluate_embeddings
from .train import (
    TrainConfig,
    fine_tune,
    graph_tensors,
    initialize_centers,
    load_pretrained,
    train_dfcn,
)

PLAN = json.loads((PROJECT / "configs/dfcn_diagnostics.json").read_text())
DEFAULT_OUTPUT = PROJECT / "results" / "dfcn_diagnostics"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _initialization(graph, seed, device, path, config):
    """Create a missing checkpoint and reject mismatched data, sizes or schedules."""
    if not path.exists():
        with atomic_output(path) as tmp:
            train_dfcn(
                graph.features,
                graph.adjacency,
                graph.spec.classes,
                seed=seed,
                config=config,
                device=device,
                pretrained_path=tmp,
            )
    saved = torch.load(path, weights_only=True, map_location="cpu")
    params = saved["model_kwargs"]
    stored = TrainConfig(**saved["config"])
    if (
        saved["seed"] != seed
        or params["input_dim"] != graph.spec.features
        or params["n_clusters"] != graph.spec.classes
        or replace(stored, finetune_epochs=0) != config
    ):
        raise ValueError(
            f"Checkpoint does not match dataset dimensions, seed or pretraining settings: {path}"
        )
    return params


def _grad_norm(loss, params):
    """Measure the gradient on shared encoders and fusion without updating .grad."""
    if not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=True)
    return torch.stack([g.norm() for g in grads]).norm().item()


def _trial(model, x, adj, config, seed, observations):
    """Run the fixed schedule without labels, capturing predeclared diagnostic snapshots."""
    if config.unit_guidance:
        initialize_centers(model, x, adj, config, seed=seed)
    shared = [
        p
        for module in (model.ae.encoder, model.igae.encoder, model.fusion)
        for p in module.parameters()
    ]
    embeddings, gradients = {}, {}

    @torch.no_grad()
    def snapshot(epoch):
        embeddings[epoch] = model.encode(x, adj).z.detach().cpu().numpy().copy()

    def probe(epoch, rec, weighted_kl):
        if epoch in observations:
            gradients[epoch] = {
                "reconstruction": _grad_norm(rec, shared),
                "weighted_kl": _grad_norm(weighted_kl, shared),
            }
            snapshot(epoch)

    history = fine_tune(model, x, adj, config, seed=seed, probe=probe)
    snapshot(config.finetune_epochs)
    return embeddings, gradients, history


def _scores(z, graph, seed, n_init):
    """Compare two readouts of the exact same embedding after training."""
    length = np.linalg.norm(z, axis=1)
    scores = {"norm_mean": float(length.mean()), "norm_std": float(length.std())}
    for label, features in (("raw", z), ("l2", normalize(z))):
        scores[label] = evaluate_embeddings(
            features, graph.labels, graph.spec.classes, seed=seed, n_init=n_init
        )
    return scores


def run_diagnostics(
    dataset: str,
    seed: int,
    *,
    variants=None,
    device="cpu",
    output=DEFAULT_OUTPUT,
    smoke=False,
    offline=False,
):
    """Yield one JSON-compatible result per requested training variant.

    All variants for a dataset and seed load the same raw-feature checkpoint.
    Smoke runs use a separate path and one epoch per stage. The CLI and
    notebook both use this entry point. B is A's L2 readout, not another fit.
    """
    dataset = dataset.lower()
    if not 0 <= seed < 2**32:
        raise ValueError("The seed must be an unsigned 32-bit integer")
    spec = DATASETS[dataset]
    selected = (
        list(PLAN["variants"]) if variants is None else list(dict.fromkeys(variants))
    )
    if not selected or set(selected) - PLAN["variants"].keys():
        raise ValueError(f"Choose variants from {list(PLAN['variants'])}")
    graph = load_dataset(dataset, offline=offline)
    base = TrainConfig(
        **PLAN["pretrain"], lr=PLAN["learning_rates"][dataset], finetune_epochs=0
    )
    if smoke:
        base = replace(base, pretrain_epochs=1, joint_epochs=1, n_init=2)
    tag = "smoke" if smoke else "pilot"
    stem = f"{dataset}-{spec.sha256[:12]}-raw-b{base.batch_size}-{seed}"
    checkpoint = PROJECT / "checkpoints" / (stem + ("-smoke" if smoke else "") + ".pt")
    architecture = _initialization(graph, seed, device, checkpoint, base)
    metadata = {
        "dataset": dataset,
        "dataset_sha256": spec.sha256,
        "seed": seed,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _digest(checkpoint),
        "architecture": architecture,
        "device": device,
        "mode": tag,
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
        "pretrain": asdict(base),
    }
    x, adj = graph_tensors(graph.features, graph.adjacency, device=device)
    for variant in selected:
        config = replace(
            base,
            finetune_epochs=1 if smoke else PLAN["epochs"],
            **PLAN["variants"][variant],
        )
        model = load_pretrained(checkpoint, device=device)
        snapshots, gradients, losses = _trial(
            model, x, adj, config, seed, PLAN["observe_after"]
        )
        scores = {
            str(epoch): _scores(z, graph, seed, config.n_init)
            for epoch, z in snapshots.items()
        }
        result = {
            **metadata,
            "variant": variant,
            "config": asdict(config),
            "scores": scores,
            "gradients": {str(k): v for k, v in gradients.items()},
            "losses": losses,
        }
        path = Path(output) / tag / dataset / f"seed-{seed}" / f"{variant}.json"
        with atomic_output(path) as tmp:
            tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        yield result


def comparison_row(result):
    """Summarize a single trial in percent, retaining both fixed readouts."""
    scores = result["scores"]
    end = scores[str(result["config"]["finetune_epochs"])]
    gradients = result["gradients"]["0"]
    rec = gradients["reconstruction"]
    return {
        "dataset": result["dataset"],
        "seed": result["seed"],
        "variant": result["variant"],
        "initial L2 ACC": round(100 * scores["0"]["l2"]["acc"], 2),
        "raw ACC": round(100 * end["raw"]["acc"], 2),
        **{
            f"L2 {key.upper()}": round(100 * value, 2)
            for key, value in end["l2"].items()
        },
        "initial KL/REC gradient ratio": float(f"{gradients['weighted_kl'] / rec:.5g}")
        if rec
        else None,
    }


def summary_csv(results):
    """Return CSV text with one row per checkpoint observation and fractional scores."""
    buffer = io.StringIO()
    writer = None
    for trial in results:
        for epoch, scores in trial["scores"].items():
            gradients = trial["gradients"].get(epoch, {})
            row = {
                key: trial[key]
                for key in (
                    "mode",
                    "dataset",
                    "seed",
                    "variant",
                    "device",
                    "checkpoint_sha256",
                )
            }
            row.update(
                epoch=epoch,
                norm_mean=scores["norm_mean"],
                norm_std=scores["norm_std"],
                rec_grad=gradients.get("reconstruction"),
                weighted_kl_grad=gradients.get("weighted_kl"),
            )
            for kind in ("raw", "l2"):
                row.update({f"{kind}_{k}": v for k, v in scores[kind].items()})
            if writer is None:
                writer = csv.DictWriter(
                    buffer, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
    return buffer.getvalue()


def log_diagnostic(result, *, mode="offline", project="dcrn-reproduction"):
    """Track one completed trial and its epoch trajectories, offline by default."""
    import wandb

    config = {
        k: v for k, v in result.items() if k not in ("scores", "gradients", "losses")
    }
    name = f"dfcn-{result['mode']}-{result['dataset']}-{result['variant']}-seed{result['seed']}"
    with wandb.init(
        project=project,
        group="dfcn-diagnostics",
        name=name,
        mode=mode,
        config=config,
        save_code=False,
    ) as run:
        for epoch in range(result["config"]["finetune_epochs"] + 1):
            record = {"epoch": epoch}
            if epoch:
                record.update(
                    {f"loss/{k}": v[epoch - 1] for k, v in result["losses"].items()}
                )
            if str(epoch) in result["scores"]:
                scores = result["scores"][str(epoch)]
                for kind in ("raw", "l2"):
                    record.update({f"{kind}/{k}": v for k, v in scores[kind].items()})
                record.update({k: scores[k] for k in ("norm_mean", "norm_std")})
            for k, v in result["gradients"].get(str(epoch), {}).items():
                record[f"gradient/{k}"] = v
            run.log(record, step=epoch)
