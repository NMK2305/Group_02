"""Compare stopping rules on a shared J4 trajectory with no label-based selection."""

import csv
import io
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .data.download import PROJECT, atomic_output
from .diagnostics import DEFAULT_OUTPUT, _scores, prepare_diagnostics, study_variants
from .evaluate import aggregate_results
from .losses import soft_assignments
from .metrics import METRICS
from .train import (
    TrainConfig,
    fine_tune,
    graph_tensors,
    initialize_centers,
    load_pretrained,
)

RULES = json.loads((PROJECT / "configs/dfcn_stopping.json").read_text())
STRATEGIES = ("fixed_short", "fixed_full", "reconstruction", "stability", "total")


def decisions(checks, rules):
    """Return stop and selected epochs using only chronological unlabeled observations.

    Loss rules restore the last meaningful improvement, even at the horizon.
    Stability requires all centers to be occupied at each qualifying check.
    """
    cap = rules["epochs"]
    expected = list(range(rules["check_every"], cap, rules["check_every"])) + [cap]
    if [row["epoch"] for row in checks] != expected:
        raise ValueError("Missing or unordered stopping checks")
    if rules["fixed_short"] not in expected or rules["warmup"] not in expected:
        raise ValueError("Fixed and warmup epochs must coincide with stopping checks")
    selected = {}
    for name, epoch in (("fixed_short", rules["fixed_short"]), ("fixed_full", cap)):
        selected[name] = dict(stop=epoch, selected=epoch, reason="fixed")
    best = {}
    streak = 0
    for row in checks:
        epoch = row["epoch"]
        if epoch < rules["warmup"]:
            continue
        for name in ("reconstruction", "total"):
            if name in selected:
                continue
            value = row[name]
            if name not in best or value < best[name][0] * (
                1 - rules["relative_improvement"]
            ):
                best[name] = value, epoch
            if epoch - best[name][1] >= rules["patience"]:
                selected[name] = dict(
                    stop=epoch, selected=best[name][1], reason="plateau"
                )
        stable = row["all_used"] and row["change"] <= rules["max_change"]
        streak = streak + 1 if stable else 0
        if "stability" not in selected and streak >= rules["stable_checks"]:
            selected["stability"] = dict(stop=epoch, selected=epoch, reason="stable")
    for name in ("reconstruction", "total", "stability"):
        if name not in selected:
            selected[name] = dict(
                stop=cap, selected=best.get(name, (None, cap))[1], reason="cap"
            )
    return {key: selected[key] for key in STRATEGIES}


def _trajectory(model, x, adj, config, seed, rules):
    """Train once and return unlabelled checks, embeddings and all epoch losses."""
    initialize_centers(model, x, adj, config, seed=seed)
    snapshots, checks = {}, []
    previous = None

    @torch.no_grad()
    def observe(epoch):
        nonlocal previous
        z = model.encode(x, adj).z
        ids = (
            soft_assignments(z, model.centers, unit_vectors=config.unit_guidance)
            .argmax(1)
            .cpu()
            .numpy()
        )
        if previous is not None:
            checks.append(
                dict(
                    epoch=epoch,
                    change=float(np.mean(ids != previous)),
                    all_used=len(np.unique(ids)) == len(model.centers),
                )
            )
            snapshots[epoch] = z.cpu().numpy().copy()
        previous = ids

    def probe(epoch, rec, weighted_kl):
        if epoch % rules["check_every"] == 0:
            observe(epoch)

    losses = fine_tune(model, x, adj, config, seed=seed, probe=probe)
    observe(config.finetune_epochs)
    for row in checks:
        end = row["epoch"]
        start = max(0, end - rules["loss_window"])
        for name, key in (("reconstruction", "reconstruction"), ("total", "finetune")):
            row[name] = float(np.mean(losses[key][start:end]))
    return checks, snapshots, losses


def run_stopping(
    dataset, seed, *, device="cpu", smoke=False, offline=False, output=DEFAULT_OUTPUT
):
    """Run the fixed policies for a seed, scoring only their selected epochs after fitting.

    Smoke mode uses a short separate schedule to check the execution path.
    Return the same JSON-compatible record that is written to the local output.
    """
    rules = RULES.copy()
    if smoke:
        rules.update(
            epochs=4,
            fixed_short=2,
            check_every=1,
            warmup=2,
            loss_window=2,
            patience=2,
            stable_checks=2,
        )
    graph, base, checkpoint, metadata = prepare_diagnostics(
        dataset, seed, device=device, smoke=smoke, offline=offline
    )
    config = replace(
        base,
        finetune_epochs=rules["epochs"],
        **study_variants(refresh_study=True)[rules["variant"]],
    )
    model = load_pretrained(checkpoint, device=device)
    metadata["architecture"] = model.architecture
    x, adj = graph_tensors(graph.features, graph.adjacency, device=device)
    checks, snapshots, losses = _trajectory(model, x, adj, config, seed, rules)
    choices = decisions(checks, rules)
    epochs = sorted({choice["selected"] for choice in choices.values()})
    scores = {
        str(epoch): _scores(snapshots[epoch], graph, seed, config.n_init)
        for epoch in epochs
    }
    result = {
        **metadata,
        "config": asdict(config),
        "rules": rules,
        "checks": checks,
        "losses": losses,
        "choices": choices,
        "scores": scores,
    }
    path = Path(output) / "stopping" / metadata["mode"] / dataset / f"seed-{seed}.json"
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    return result


def selection_rows(trials):
    """Return one row per seed and policy with paired raw and normalized scores."""
    rows = []
    for trial in trials:
        if decisions(trial["checks"], trial["rules"]) != trial["choices"]:
            raise ValueError("Recorded decisions differ from the unlabeled trace")
        for name in STRATEGIES:
            choice = trial["choices"][name]
            scores = trial["scores"][str(choice["selected"])]
            row = {
                key: trial[key]
                for key in ("dataset", "mode", "seed", "checkpoint_sha256")
            }
            row.update(wandb_id=trial.get("wandb_id"), strategy=name, **choice)
            for kind in ("raw", "l2"):
                row.update(
                    {
                        f"{kind}_{metric}": value
                        for metric, value in scores[kind].items()
                    }
                )
            rows.append(row)
    return rows


def stopping_summary(trials):
    """Report means and population SDs in percent for each policy on the same seeds."""
    trials = list(trials)
    if not trials:
        raise ValueError("A stopping summary requires at least one trajectory")
    keys = (
        "dataset",
        "dataset_sha256",
        "mode",
        "rules",
        "device",
        "torch_threads",
    )
    # Compare older records using the defaults in effect when they were saved.
    configs = {TrainConfig(**t["config"]) for t in trials}
    defaults = dict(
        graph_activation="relu",
        ae_negative_slope=0.0,
        sigmoid_adjacency=False,
        node_count=None,
    )
    architectures = {
        json.dumps({**defaults, **t["architecture"]}, sort_keys=True) for t in trials
    }
    if (
        len(configs) != 1
        or len(architectures) != 1
        or any(t[key] != trials[0][key] for t in trials for key in keys)
    ):
        raise ValueError("Inconsistent data or training settings")
    selections = selection_rows(trials)
    summary = []
    for name in STRATEGIES:
        group = [r for r in selections if r["strategy"] == name]
        row = dict(
            strategy=name,
            seeds=len(group),
            mean_stop=round(float(np.mean([r["stop"] for r in group])), 2),
            mean_selected=round(float(np.mean([r["selected"] for r in group])), 2),
        )
        for kind in ("raw", "l2"):
            metrics = aggregate_results(
                [
                    {"seed": r["seed"], **{m: r[f"{kind}_{m}"] for m in METRICS}}
                    for r in group
                ]
            )
            for m, stats in metrics.items():
                for stat in ("mean", "std"):
                    row[f"{kind}_{m}_{stat}_pct"] = round(100 * stats[stat], 2)
        summary.append(row)
    return summary


def cohort_summary(trials):
    """Separate the original DBLP pilot seeds from new seeds, also reporting the combined set."""
    trials = list(trials)
    groups = {"all": trials}
    if trials and trials[0]["dataset"] == "dblp" and trials[0]["mode"] == "pilot":
        groups["prior"] = [r for r in trials if r["seed"] <= 2]
        groups["new"] = [r for r in trials if r["seed"] > 2]
    return [
        {"group": name, **row}
        for name, group in groups.items()
        if group
        for row in stopping_summary(group)
    ]


def trace_rows(trials):
    """Flatten every unlabeled policy check for independent decision replay."""
    return [
        {"dataset": t["dataset"], "seed": t["seed"], **row}
        for t in trials
        for row in t["checks"]
    ]


def csv_text(rows):
    """Serialize a nonempty table of scalar dictionaries with a header."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def log_stopping(trial, *, mode="offline", project="dcrn-reproduction"):
    """Log one physical training run with five policy outcomes and return its W&B ID."""
    import wandb

    config = {
        k: v
        for k, v in trial.items()
        if k not in ("losses", "checks", "scores", "choices", "wandb_id")
    }
    checks = {row["epoch"]: row for row in trial["checks"]}
    name = f"stopping-{trial['mode']}-{trial['dataset']}-seed{trial['seed']}"
    with wandb.init(
        project=project,
        group="dfcn-stopping",
        name=name,
        mode=mode,
        config=config,
        save_code=False,
    ) as run:
        for epoch in range(1, trial["rules"]["epochs"] + 1):
            record = {f"loss/{k}": v[epoch - 1] for k, v in trial["losses"].items()}
            if epoch in checks:
                record.update({f"check/{k}": v for k, v in checks[epoch].items()})
            run.log(record, step=epoch)
        for row in selection_rows([trial]):
            run.summary.update(
                {
                    f"{row['strategy']}/{k}": v
                    for k, v in row.items()
                    if k in ("stop", "selected", "reason")
                    or k.startswith(("raw_", "l2_"))
                }
            )
        return run.id
