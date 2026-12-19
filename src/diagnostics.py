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
from .evaluate import aggregate_results, compare_with_paper, evaluate_embeddings
from .losses import soft_assignments, target_distribution
from .metrics import evaluate_clustering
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
CENTER_METRICS = (
    "target_acc",
    "target_confidence",
    "igae_largest_share",
    "center_norm",
)
REFRESH_METRICS = (
    "active_epoch",
    "active_acc",
    "active_confidence",
    "target_disagreement",
)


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


def _center_snapshot(encoded, centers, unit_guidance):
    """Record full-graph assignment diagnostics without accessing class labels."""
    q = soft_assignments(encoded.z, centers, unit_vectors=unit_guidance)
    p = target_distribution(q)
    graph_q = soft_assignments(encoded.z_igae, centers, unit_vectors=unit_guidance)
    counts = torch.bincount(graph_q.argmax(1).cpu(), minlength=len(centers))
    return {
        "target_ids": p.argmax(1).cpu().numpy(),
        "target_confidence": p.amax(1).mean().item(),
        "igae_largest_share": counts.max().item() / len(graph_q),
        "center_norm": centers.norm(dim=1).mean().item(),
    }


def _trial(
    model, x, adj, config, seed, observations, *, center_stats=None, refresh_epochs=None
):
    """Run the fixed schedule without labels, capturing predeclared diagnostic snapshots."""
    if config.normalize_initialization:
        initialize_centers(model, x, adj, config, seed=seed)
    shared = [
        p
        for module in (model.ae.encoder, model.igae.encoder, model.fusion)
        for p in module.parameters()
    ]
    embeddings, gradients = {}, {}
    active = None

    def on_target(epoch, target):
        nonlocal active
        refresh_epochs.append(epoch)
        active = target

    @torch.no_grad()
    def snapshot(epoch):
        encoded = model.encode(x, adj)
        embeddings[epoch] = encoded.z.cpu().numpy().copy()
        if center_stats is not None:
            center_stats[epoch] = _center_snapshot(
                encoded, model.centers, config.unit_guidance
            )
            if active is not None:
                stats = center_stats[epoch]
                used = active.argmax(1).cpu().numpy()
                stats.update(
                    active_ids=used,
                    active_epoch=refresh_epochs[-1],
                    active_confidence=active.amax(1).mean().item(),
                    target_disagreement=float(np.mean(used != stats["target_ids"])),
                )

    def probe(epoch, rec, weighted_kl):
        if epoch in observations:
            gradients[epoch] = {
                "reconstruction": _grad_norm(rec, shared),
                "weighted_kl": _grad_norm(weighted_kl, shared),
            }
            snapshot(epoch)

    history = fine_tune(
        model,
        x,
        adj,
        config,
        seed=seed,
        probe=probe,
        on_target=on_target if refresh_epochs is not None else None,
    )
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


def study_variants(*, center_study=False, refresh_study=False):
    """Resolve one study's configuration overrides, using J for every refresh trial."""
    if center_study and refresh_study:
        raise ValueError("Select only one study")
    if refresh_study:
        return {
            code: {**PLAN["center_variants"]["J"], "target_interval": interval}
            for code, interval in PLAN["refresh_intervals"].items()
        }
    return PLAN["center_variants" if center_study else "variants"]


def prepare_diagnostics(dataset, seed, *, device="cpu", smoke=False, offline=False):
    """Load a verified graph and return its base config, checkpoint path and metadata."""
    if not 0 <= seed < 2**32:
        raise ValueError("The seed must be an unsigned 32-bit integer")
    spec = DATASETS[dataset]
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
        "torch_threads": torch.get_num_threads(),
        "mode": tag,
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
        "pretrain": asdict(base),
    }
    return graph, base, checkpoint, metadata


def run_diagnostics(
    dataset: str,
    seed: int,
    *,
    variants=None,
    device="cpu",
    output=DEFAULT_OUTPUT,
    smoke=False,
    offline=False,
    center_study=False,
    refresh_study=False,
):
    """Yield one JSON-compatible result per requested training variant.

    All variants for a dataset and seed load the same raw-feature checkpoint.
    Smoke runs use a separate path and one epoch per stage. The CLI and
    notebook both use this entry point. B is A's L2 readout, not another fit.
    Set center_study to compare center initialization and Student-t geometry
    independently. Set refresh_study to change only J's target interval.
    These trials use separate output paths and W&B groups.
    """
    dataset = dataset.lower()
    options = study_variants(center_study=center_study, refresh_study=refresh_study)
    study = "refresh" if refresh_study else "centers" if center_study else None
    selected = list(options) if variants is None else list(dict.fromkeys(variants))
    if not selected or set(selected) - options.keys():
        raise ValueError(f"Choose variants from {list(options)}")
    if study:
        output = Path(output) / study
    graph, base, checkpoint, metadata = prepare_diagnostics(
        dataset, seed, device=device, smoke=smoke, offline=offline
    )
    tag = metadata["mode"]
    if study:
        metadata["study"] = study
    x, adj = graph_tensors(graph.features, graph.adjacency, device=device)
    for variant in selected:
        config = replace(
            base,
            finetune_epochs=1 if smoke else PLAN["epochs"],
            **options[variant],
        )
        model = load_pretrained(checkpoint, device=device)
        center_stats = {} if study else None
        refresh_epochs = [] if refresh_study else None
        snapshots, gradients, losses = _trial(
            model,
            x,
            adj,
            config,
            seed,
            PLAN["observe_after"],
            center_stats=center_stats,
            refresh_epochs=refresh_epochs,
        )
        scores = {
            str(epoch): _scores(z, graph, seed, config.n_init)
            for epoch, z in snapshots.items()
        }
        if center_stats is not None:
            for epoch, stats in center_stats.items():
                target = evaluate_clustering(graph.labels, stats.pop("target_ids"))
                if refresh_study:
                    stats["active_acc"] = evaluate_clustering(
                        graph.labels, stats.pop("active_ids")
                    )["acc"]
                scores[str(epoch)].update(stats, target_acc=target["acc"])
        result = {
            **metadata,
            "variant": variant,
            "config": asdict(config),
            "scores": scores,
            "gradients": {str(k): v for k, v in gradients.items()},
            "losses": losses,
        }
        if refresh_study:
            result["refresh_epochs"] = refresh_epochs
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
        **(
            {"initial target ACC": round(100 * scores["0"]["target_acc"], 2)}
            if "target_acc" in scores["0"]
            else {}
        ),
        "raw ACC": round(100 * end["raw"]["acc"], 2),
        **{
            f"L2 {key.upper()}": round(100 * value, 2)
            for key, value in end["l2"].items()
        },
        "initial KL/REC gradient ratio": float(f"{gradients['weighted_kl'] / rec:.5g}")
        if rec
        else None,
    }


def center_summary(trials):
    """Summarize complete pairs of center trials as final percentage means and SDs.

    Require each seed to have all four variants from the same checkpoint.
    Compare the raw readout by default and include the L2 readout separately.
    """
    return _paired_summary(trials, "centers", PLAN["center_variants"])


def refresh_summary(trials):
    """Validate actual target construction epochs and summarize all five J schedules."""
    return _refresh_summary(list(trials), study_variants(refresh_study=True))


def acm_summary(trials):
    """Compare matched ACM J1/J4 fits and the fixed J4 epoch-100 snapshot.

    Return percentages for both readouts, plus signed gaps in percentage
    points and absolute relative errors against DCRN Table 3's DFCN column.
    """
    trials = list(trials)
    for trial in trials:
        if (
            trial["dataset"] != "acm"
            or trial["mode"] != "pilot"
            or trial["config"]["finetune_epochs"] != 200
        ):
            raise ValueError("Expected 200-epoch ACM pilot runs")
        if "200" not in trial["scores"] or (
            trial["variant"] == "J4" and "100" not in trial["scores"]
        ):
            raise ValueError("Missing fixed ACM observation")
    variants = study_variants(refresh_study=True)
    return _refresh_summary(
        trials,
        {code: variants[code] for code in ("J1", "J4")},
        endpoints=[("J1", 200), ("J4", 200), ("J4", 100)],
        reference={"acc": 90.90, "nmi": 69.40, "ari": 74.90, "macro_f1": 90.80},
    )


def _refresh_summary(trials, variants, **kwargs):
    """Check target construction times before aggregating paired outcomes."""
    for trial in trials:
        epochs = trial["config"]["finetune_epochs"]
        interval = trial["config"]["target_interval"]
        expected = list(range(0, epochs, interval)) if interval is not None else [0]
        if trial["refresh_epochs"] != expected:
            raise ValueError("Unexpected target construction epochs")
        for epoch, scores in trial["scores"].items():
            if scores["active_epoch"] != max(e for e in expected if e <= int(epoch)):
                raise ValueError("Active target does not match the refresh schedule")
    return _paired_summary(trials, "refresh", variants, **kwargs)


def _paired_summary(trials, study, variants, *, endpoints=None, reference=None):
    """Require matched settings, checkpoints and complete seed coverage per variant."""
    groups = {code: [] for code in variants}
    checkpoints = {}
    common = None
    for trial in trials:
        seed, code = trial["seed"], trial["variant"]
        if trial.get("study") != study or code not in variants:
            raise ValueError(f"Expected {study} trials")
        config = trial["config"].copy()
        if any(config.pop(k) != v for k, v in variants[code].items()):
            raise ValueError("Incorrect settings for variant")
        settings = (
            trial["dataset"],
            trial["dataset_sha256"],
            trial["architecture"],
            trial["mode"],
            trial["device"],
            trial["torch_threads"],
            config,
        )
        if common is not None and settings != common:
            raise ValueError("Paired trials have different data or training settings")
        common = settings
        digest = trial["checkpoint_sha256"]
        if checkpoints.setdefault(seed, digest) != digest:
            raise ValueError(f"Different checkpoints for seed {seed}")
        groups[code].append(trial)
    if not checkpoints or any(not group for group in groups.values()):
        raise ValueError("At least one paired seed is required for all variants")
    rows = []
    for code, epoch in endpoints or [(key, None) for key in groups]:
        group = groups[code]
        end = group[0]["config"]["finetune_epochs"] if epoch is None else epoch
        for readout in ("raw", "l2"):
            values = [
                {"seed": t["seed"], **t["scores"][str(end)][readout]} for t in group
            ]
            summary = aggregate_results(values, expected_seeds=checkpoints)
            row = {
                "variant": code,
                **variants[code],
                "readout": readout,
                "seeds": len(group),
            }
            if study == "refresh":
                row["target_interval"] = row["target_interval"] or "frozen"
                row["target_builds"] = sum(e < end for e in group[0]["refresh_epochs"])
            if epoch is not None:
                row["epoch"] = epoch
            for metric, stats in summary.items():
                for stat in ("mean", "std"):
                    row[f"{metric}_{stat}_pct"] = round(100 * stats[stat], 2)
            if reference is not None:
                for metric, comparison in compare_with_paper(
                    summary, reference
                ).items():
                    for key in ("paper_pct", "gap_pp", "relative_error_pct"):
                        row[f"{metric}_{key}"] = round(comparison[key], 2)
            rows.append(row)
    return rows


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
            if trial.get("study") in ("centers", "refresh"):
                row.update(
                    unit_init=trial["config"]["unit_init"],
                    unit_guidance=trial["config"]["unit_guidance"],
                    wandb_id=trial.get("wandb_id"),
                    **{key: scores[key] for key in CENTER_METRICS},
                )
            if trial.get("study") == "refresh":
                row.update(
                    target_interval=trial["config"]["target_interval"] or "frozen",
                    target_builds=len(trial["refresh_epochs"]),
                    **{key: scores[key] for key in REFRESH_METRICS},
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
    """Track a trial's losses and scores and return the W&B run ID, offline by default."""
    import wandb

    config = {
        k: v for k, v in result.items() if k not in ("scores", "gradients", "losses")
    }
    name = f"dfcn-{result['mode']}-{result['dataset']}-{result['variant']}-seed{result['seed']}"
    study = result.get("study")
    with wandb.init(
        project=project,
        group=f"dfcn-{study}" if study else "dfcn-diagnostics",
        name=f"{study}-{name}" if study else name,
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
                if study:
                    record.update({f"centers/{k}": scores[k] for k in CENTER_METRICS})
                if study == "refresh":
                    record.update({f"refresh/{k}": scores[k] for k in REFRESH_METRICS})
            if study == "refresh":
                record["refresh/target_built"] = int(epoch in result["refresh_epochs"])
            for k, v in result["gradients"].get(str(epoch), {}).items():
                record[f"gradient/{k}"] = v
            run.log(record, step=epoch)
        return run.id
