"""Measure branch quality and center usage at fixed DFCN stage boundaries."""

import csv
import io
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from .data import load_dataset
from .data.download import atomic_output
from .diagnostics import DEFAULT_OUTPUT, PLAN, _scores
from .losses import soft_assignments, target_distribution
from .metrics import evaluate_clustering
from .train import TrainConfig, train_dfcn

VARIANTS = {
    "baseline": {},
    "independent_no_adj": {"independent_adjacency_weight": 0.0},
    "joint_no_adj": {"joint_adjacency_weight": 0.0},
    "tanh": {"graph_activation": "tanh"},
    "l1": {"feature_norm": "l1"},
    "l2": {"feature_norm": "l2"},
    "full_graph": {"batch_size": None},
}


@torch.no_grad()
def _capture(model, x, adj, stage):
    """Copy full-graph vectors and fusion coefficients without reading labels."""
    encoded = model.encode(x, adj)
    return {
        "vectors": {
            key: value.cpu().clone()
            for key, value in (
                ("ae", encoded.z_ae),
                ("igae", encoded.z_igae),
                ("fused", encoded.z),
            )
        },
        "alpha": model.fusion.alpha.mean().item(),
        "beta": model.fusion.beta.item(),
        "centers": None
        if stage == "independent"
        else model.centers.detach().cpu().clone(),
    }


def _score_stage(snapshot, graph, seed, n_init):
    """Compare each encoder with the centers shared during training.

    At the independent boundary the network has no centers yet, so fit a
    temporary set on fused vectors. Later boundaries use actual model centers.
    The separate K-means evaluations never feed back into training.
    """
    vectors = snapshot["vectors"]
    k = graph.spec.classes
    centers = snapshot["centers"]
    if centers is None:
        centers = torch.from_numpy(
            KMeans(n_clusters=k, n_init=n_init, random_state=seed)
            .fit(vectors["fused"].numpy())
            .cluster_centers_
        )
    result = {key: snapshot[key] for key in ("alpha", "beta")}
    for name, z in vectors.items():
        q = soft_assignments(z, centers)
        ids = q.argmax(1).numpy()
        result[name] = {
            **_scores(z.numpy(), graph, seed, n_init),
            "counts": np.bincount(ids, minlength=k).tolist(),
            "shared": evaluate_clustering(graph.labels, ids),
        }
        if name == "fused":
            result["target"] = evaluate_clustering(
                graph.labels, target_distribution(q).argmax(1).numpy()
            )
    return result


def run_stage_trial(
    dataset,
    variant,
    seed,
    *,
    device="cpu",
    smoke=False,
    offline=False,
    finetune=False,
    output=DEFAULT_OUTPUT,
):
    """Train one fresh seed and return branch scores after independent and joint training.

    The optional final stage uses the unmodified triplet loss and its own fixed
    schedule. Only the selected intervention differs from the baseline.
    """
    if not 0 <= seed < 2**32:
        raise ValueError("The seed must be an unsigned 32-bit integer")
    opts = VARIANTS[variant].copy()
    norm = opts.pop("feature_norm", None)
    activation = opts.pop("graph_activation", "relu")
    settings = {**PLAN["pretrain"], **opts}
    if smoke:
        settings.update(pretrain_epochs=1, joint_epochs=1, n_init=2)
    config = TrainConfig(
        **settings,
        lr=PLAN["learning_rates"][dataset],
        finetune_epochs=(1 if smoke else PLAN["epochs"]) if finetune else 0,
    )
    graph = load_dataset(dataset, offline=offline)
    features = graph.features if norm is None else normalize(graph.features, norm=norm)
    snapshots = {}

    def capture(stage, model, x, adj):
        snapshots[stage] = _capture(model, x, adj, stage)

    mode = "smoke" if smoke else "pilot"
    scope = "full" if finetune else "pretrain"
    path = (
        Path(output)
        / "stages"
        / mode
        / dataset
        / f"seed-{seed}"
        / f"{variant}-{scope}.json"
    )
    fit = train_dfcn(
        features,
        graph.adjacency,
        graph.spec.classes,
        seed=seed,
        device=device,
        config=config,
        model_kwargs={"graph_activation": activation},
        stage_observer=capture,
    )
    result = {
        "variant": variant,
        "seed": seed,
        "dataset": dataset,
        "dataset_sha256": graph.spec.sha256,
        "device": device,
        "mode": mode,
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "feature_norm": norm,
        "config": asdict(config),
        "architecture": fit.model.architecture,
        "losses": fit.loss_history,
        "stages": {
            name: _score_stage(s, graph, seed, config.n_init)
            for name, s in snapshots.items()
        },
    }
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    return result


def stage_rows(trial):
    """Yield flat stage metrics and training identifiers, keeping scores as fractions."""
    for stage, values in trial["stages"].items():
        row = {
            key: trial[key]
            for key in ("dataset", "seed", "variant", "mode", "device", "torch_threads")
        }
        row.update(
            scope="full" if trial["config"]["finetune_epochs"] else "pretrain",
            stage=stage,
            alpha=values["alpha"],
            beta=values["beta"],
        )
        for name in ("ae", "igae", "fused"):
            branch = values[name]
            counts = branch["counts"]
            row[f"{name}_norm"] = branch["norm_mean"]
            row[f"{name}_largest_share"] = max(counts) / sum(counts)
            row[f"{name}_centers_used"] = sum(n > 0 for n in counts)
            row[f"{name}_shared_acc"] = branch["shared"]["acc"]
            for readout in ("raw", "l2"):
                row[f"{name}_{readout}_acc"] = branch[readout]["acc"]
        row["target_acc"] = values["target"]["acc"]
        for readout in ("raw", "l2"):
            for key in ("nmi", "ari", "macro_f1"):
                row[f"fused_{readout}_{key}"] = values["fused"][readout][key]
        yield row


def stage_csv(trials):
    """Return one CSV row per observed stage, with unrounded fractional scores."""
    rows = [row for trial in trials for row in stage_rows(trial)]
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def log_stage_trial(trial, *, mode="offline", project="dcrn-reproduction"):
    """Record one completed seed, including phase-specific losses and boundary scores."""
    import wandb

    config = {k: v for k, v in trial.items() if k not in ("stages", "losses")}
    scope = "full" if trial["config"]["finetune_epochs"] else "pretrain"
    name = f"stages-{trial['mode']}-{trial['dataset']}-{trial['variant']}-{scope}-seed{trial['seed']}"
    losses = trial["losses"]
    phases = {
        "independent": ("ae", "igae"),
        "joint": ("joint",),
        "finetune": ("finetune", "kl", "reconstruction"),
    }
    with wandb.init(
        project=project,
        group="dfcn-stages",
        name=name,
        mode=mode,
        config=config,
        save_code=False,
    ) as run:
        for row in stage_rows(trial):
            phase = row["stage"]
            keys = phases[phase]
            epochs = len(losses[keys[0]])
            for i in range(epochs):
                metrics = {f"loss/{key}": losses[key][i] for key in keys}
                if i == epochs - 1:
                    metrics.update(
                        {
                            f"{phase}/{key}": value
                            for key, value in row.items()
                            if key not in config and key not in ("stage", "scope")
                        }
                    )
                run.log(metrics)
