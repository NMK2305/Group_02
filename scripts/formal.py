"""Run frozen DCRN-A and matched controls, one restartable endpoint at a time."""

import argparse
import csv
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, pstdev

import torch

from scripts import run_dcrn as runner
from scripts.attribute_control import export_attributes
from src.data import DATASETS, load_dataset
from src.data.download import PROJECT, atomic_output
from src.diagnostics import _digest
from src.evaluate import aggregate_results, compare_with_paper
from src.metrics import METRICS
from src.stopping import csv_text
from src.train import revised_dblp
from src.train_dcrn import DCRNConfig, VARIANTS

FROZEN = "0748aa88c69f3c90013a911b2b9f3f9afdaf20e5273ea572bd0132f50a23adf3"
ORIGINAL = ("dblp", "cite", "acm", "amap", "pubmed", "corafull")
SEEDS = tuple(range(10))
A = "DCRN-A"
RANDOM = "Random-10"
MAIN = (A, "DFCN")
STUDIES = {
    "main": (ORIGINAL, MAIN),
    "paper": (ORIGINAL, (*MAIN, "Baseline-P", "Baseline-D")),
    "dual": (ORIGINAL, ("DFCN", "Baseline-S", "Baseline-F", "Baseline-D")),
    "custom": (("dblp", "acm"), (A, RANDOM)),
    "wiki": (("wiki",), MAIN),
}
MODELS = {
    A: "Baseline-P-D",
    "DFCN": "Baseline",
    RANDOM: "Baseline-P-D",
    **{k: k for k in ("Baseline-P", "Baseline-D", "Baseline-S", "Baseline-F")},
}
DEFAULT = PROJECT / "results/formal"


def settings(dataset, model, smoke):
    """Build the frozen training settings of one model on one dataset.

    Args:
        dataset: Dataset key, e.g. "dblp".
        model: Pipeline model name (DCRN-A, DFCN, Baseline-P, ..., Random-10).
        smoke: Use the one-epoch smoke schedule instead of the paper schedule.

    Returns:
        Tuple (config, pretraining, architecture): the DCRNConfig for
        fine-tuning (400 epochs, the paper's learning rate and alpha), the
        pretraining TrainConfig as a dict, and the DFCN constructor arguments.
    """
    spec = DATASETS[dataset]
    base, options = revised_dblp(spec.nodes)
    base = replace(base, normalization="symmetric", finetune_epochs=0)
    if smoke:
        base = replace(base, pretrain_epochs=1, joint_epochs=1)
    cfg = DCRNConfig(
        variant=MODELS[model],
        epochs=1 if smoke else 400,
        lr=runner.LEARNING_RATES[dataset],
        alpha=0.1 if dataset == "pubmed" else 0.2,
        edge_mode="random" if model == RANDOM else "similarity",
    )
    architecture = dict(
        **options,
        n_clusters=spec.classes,
        latent_dim=20,
        block_size=1024,
        input_dim=50 if dataset == "dblp" else spec.features,
    )
    return cfg, asdict(base), json.loads(json.dumps(architecture))


def validate(record, dataset, seed, model, smoke=False):
    """Reject a different method, schedule, dataset, source or incomplete history.

    Args:
        record: Saved endpoint JSON of one run.
        dataset: Expected dataset key.
        seed: Expected seed.
        model: Expected pipeline model name.
        smoke: Whether the record should come from a smoke run.

    Returns:
        None when the record matches the frozen settings.

    Raises:
        ValueError: If any setting, the loss history or the scores differ.
    """
    cfg, pre, arch = settings(dataset, model, smoke)
    expected = dict(
        dataset=dataset,
        dataset_sha256=DATASETS[dataset].sha256,
        source_sha256=FROZEN,
        seed=seed,
        variant=cfg.variant,
        smoke=smoke,
        epoch=cfg.epochs,
        config=asdict(cfg),
        architecture=arch,
        pretraining=pre,
        preprocessing="pca50-full" if dataset == "dblp" else "raw",
        correlation_mode="fused",
        propagation_mode="fused",
        fusion="node",
        readout_k=DATASETS[dataset].classes,
        edge_mode=cfg.edge_mode,
        feature_weighting="expanded",
        kl_mode="mixture",
        edge_drop=0.1,
        gamma=1000,
    )
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{dataset} {seed} {model}: unexpected {key}")
    losses = record["losses"]
    terms = ("reconstruction", "kl", *VARIANTS[cfg.variant])
    if set(losses) != {"total", *terms} or any(
        len(v) != cfg.epochs or not all(map(math.isfinite, v)) for v in losses.values()
    ):
        raise ValueError("Incomplete loss history")
    weights = dict(kl=cfg.kl_weight, propagation=cfg.gamma)
    for i, total in enumerate(losses["total"]):
        expected_loss = sum(losses[k][i] * weights.get(k, 1) for k in terms)
        if not math.isclose(total, expected_loss, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f"Incorrect weighted loss at epoch {i + 1}")
    aggregate_results([dict(seed=seed, **record["scores"])])
    if len(record["checkpoint_sha256"]) != 64:
        raise ValueError("Invalid checkpoint hash")


def folder(root, dataset, seed):
    """Return the directory holding one seed's checkpoint and endpoints.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        seed: Seed in 0-9.

    Returns:
        Path root/runs/<dataset>/<seed>/seed-<seed>.
    """
    return root / "runs" / dataset / str(seed) / f"seed-{seed}"


def save(path, value):
    """Write a JSON value atomically, rejecting NaN and infinity.

    Args:
        path: Destination file.
        value: JSON-serializable value.
    """
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(value, allow_nan=False) + "\n")


def endpoint(directory, model):
    # The first CPU runs were started with the generic command-line runner.
    """Return the endpoint file of one model, accepting the legacy DCRN-A name.

    Args:
        directory: Seed directory from folder().
        model: Pipeline model name.

    Returns:
        Path of <model>.json, or of Baseline-P-D.json for early DCRN-A runs.

    Raises:
        ValueError: If both DCRN-A files exist.
    """
    legacy = directory / "Baseline-P-D.json"
    current = directory / f"{model}.json"
    if model == A and legacy.exists():
        if current.exists():
            raise ValueError(f"Duplicate DCRN-A endpoint in {directory}")
        return legacy
    return current


def checkpoint_for(args, dataset, seed, directory):
    """Keep the clean joint checkpoint across studies and verify it before reuse.

    Args:
        args: Runner arguments; device and smoke are recorded in the receipt.
        dataset: Dataset key.
        seed: Seed of the checkpoint.
        directory: Seed directory from folder().

    Returns:
        Path of joint.pt, pretrained once per dataset, seed, device and torch
        version and shared by every model of that seed.

    Raises:
        ValueError: If the checkpoint, its receipt or the runtime changed.
    """
    path = directory / "joint.pt"
    receipt = directory / "joint.json"
    identity = dict(
        dataset=dataset,
        dataset_sha256=DATASETS[dataset].sha256,
        seed=seed,
        source=FROZEN,
        device=args.device,
        smoke=args.smoke,
        torch=str(torch.__version__),
    )
    if receipt.exists():
        if json.loads(receipt.read_text()) != dict(**identity, sha256=_digest(path)):
            raise ValueError(f"Checkpoint or runtime changed in {directory}")
        return path
    if path.exists():
        # Import an existing CLI run only when its complete endpoint attests the file.
        r = json.loads(endpoint(directory, A).read_text())
        validate(r, dataset, seed, A, args.smoke)
        if r["checkpoint_sha256"] != _digest(path) or (
            r["device"],
            r["torch_version"],
        ) != (args.device, str(torch.__version__)):
            raise ValueError("Unverified CLI checkpoint")
    else:
        graph = load_dataset(dataset, offline=True)
        path = runner.prepare(graph, runner.features_for(graph), seed, args)
    save(receipt, dict(**identity, sha256=_digest(path)))
    return path


def run_seed(root, dataset, seed, models, device, smoke, log=True, *, online=False):
    """Save and validate each endpoint before logging it to the selected destination.

    Args:
        root: Output root of the study.
        dataset: Dataset key.
        seed: Seed in 0-9.
        models: Pipeline model names to train; completed ones are skipped.
        device: "cpu" or "cuda".
        smoke: Use the one-epoch schedule.
        log: Log runs to W&B (offline unless online is set).
        online: Upload runs not yet synced online; needs WANDB_API_KEY.

    Returns:
        None. Each model writes root/runs/<dataset>/<seed>/seed-<seed>/<model>.json.

    Raises:
        ValueError: If online logging is requested without a formal run and key.
    """
    if online and (smoke or not log or not os.environ.get("WANDB_API_KEY", "").strip()):
        raise ValueError("Online logging requires a formal run and WANDB_API_KEY")
    if runner.source_digest() != FROZEN:
        raise ValueError("Source differs from the frozen backbone")
    torch.set_num_threads(1)
    directory = folder(root, dataset, seed)
    directory.mkdir(parents=True, exist_ok=True)
    for model in models:
        cfg, _, _ = settings(dataset, model, smoke)
        args = runner.parse_args(
            [
                "--dataset",
                dataset,
                "--seeds",
                str(seed),
                "--variants",
                cfg.variant,
                "--edge-mode",
                cfg.edge_mode,
                "--device",
                device,
                "--output",
                str(directory.parent),
                *(["--smoke"] if smoke else []),
            ],
            resume=True,
        )
        path = checkpoint_for(args, dataset, seed, directory)
        report = endpoint(directory, model)
        if not report.exists():
            print("Starting", dataset, seed, model, flush=True)
            runner.run(args, checkpoint=path, experiment=model)
        record = json.loads(report.read_text())
        validate(record, dataset, seed, model, smoke)
        if record["checkpoint_sha256"] != _digest(path) or record["device"] != device:
            raise ValueError(f"Mismatched checkpoint or device for {report}")
        if log:
            if online and record.get("wandb_mode") != "online":
                if record.get("wandb_id"):
                    record.setdefault("offline_wandb_id", record["wandb_id"])
                record["wandb_id"] = runner.log_run(record, online=True)
                record["wandb_mode"] = "online"
                save(report, record)
            elif not online and not record.get("wandb_id"):
                record["wandb_id"] = runner.log_run(record, online=False)
                record["wandb_mode"] = "offline"
                save(report, record)


def references():
    """Read the published scores of Tables 3 and 4.

    Returns:
        Dict from (table, dataset, model, metric) to (mean_pct, std_pct),
        read from configs/paper_scores.csv.
    """
    with (PROJECT / "configs/paper_scores.csv").open() as stream:
        return {
            (r["table"], r["dataset"], r["model"], r["metric"]): (
                float(r["mean_pct"]),
                float(r["std_pct"]),
            )
            for r in csv.DictReader(stream)
        }


def read_runs(root, smoke):
    """Load and validate every saved endpoint under root.

    Args:
        root: Output root of the study.
        smoke: Read smoke records instead of formal ones.

    Returns:
        Dict from (dataset, model, seed) to a flat row with identity fields
        and the four fractional scores.

    Raises:
        ValueError: If a record is invalid, or models of one seed used
            different runtimes or initial checkpoints.
    """
    runs = {}
    for dataset in DATASETS:
        runtime = None
        for seed in SEEDS:
            digest = None
            for model in MODELS:
                path = endpoint(folder(root, dataset, seed), model)
                if not path.exists():
                    continue
                r = json.loads(path.read_text())
                validate(r, dataset, seed, model, smoke)
                runtime = runtime or (r["device"], r["torch_version"])
                digest = digest or r["checkpoint_sha256"]
                if (
                    runtime != (r["device"], r["torch_version"])
                    or digest != r["checkpoint_sha256"]
                ):
                    raise ValueError(
                        f"Mixed runtime or unmatched initialization at {path}"
                    )
                runs[dataset, model, seed] = dict(
                    dataset=dataset,
                    model=model,
                    seed=seed,
                    dataset_sha256=r["dataset_sha256"],
                    source=r["source_sha256"],
                    checkpoint_sha256=digest,
                    device=r["device"],
                    torch_version=r["torch_version"],
                    git_head=r["git_head"],
                    wandb_id=r.get("wandb_id", ""),
                    **r["scores"],
                )
    return runs


def summarize(root, smoke=False):
    """Rebuild the summary tables from all saved endpoints.

    Writes endpoints.csv, one <study>.csv per study (mean and population std
    in percent, published values, gap_pp and relative error once all 10 seeds
    exist) and pairs.csv (paired changes within each seed).

    Args:
        root: Output root of the study.
        smoke: Only write endpoints.csv for smoke runs.

    Returns:
        None.
    """
    runs = read_runs(root, smoke)
    if runs:
        with atomic_output(root / "endpoints.csv") as tmp:
            tmp.write_text(csv_text(list(runs.values())))
    if smoke:
        return
    export_attributes(root)
    if (root / "attributes.csv").exists():
        with (root / "attributes.csv").open() as stream:
            for row in csv.DictReader(stream):
                dataset = row["dataset"]
                seed = int(row["seed"])
                key = (dataset, "K-Means", seed)
                if (
                    row["source"] != FROZEN
                    or row["dataset_sha256"] != DATASETS[dataset].sha256
                    or row["n_init"] != "20"
                    or row["model"] != "K-Means"
                    or seed not in SEEDS
                    or key in runs
                ):
                    raise ValueError("Invalid attribute control")
                runs[key] = dict(
                    dataset=dataset,
                    seed=seed,
                    model="K-Means",
                    **{k: float(row[k]) for k in METRICS},
                )
    refs = references()
    for study, (datasets, models) in STUDIES.items():
        rows = []
        if study in ("main", "wiki"):
            models = (*models, "K-Means")
        table = {"main": "3", "paper": "4"}.get(study)
        for dataset in datasets:
            for model in models:
                group = [
                    runs[dataset, model, s]
                    for s in SEEDS
                    if (dataset, model, s) in runs
                ]
                complete = len(group) == len(SEEDS)
                scores = (
                    aggregate_results(group, expected_seeds=SEEDS if complete else None)
                    if group
                    else {}
                )
                reference = {
                    k: refs.get((table, dataset, model, k), (None, None))[0]
                    for k in METRICS
                }
                comparison = compare_with_paper(scores, reference) if complete else {}
                for metric in METRICS:
                    rows.append(
                        dict(
                            dataset=dataset,
                            model=model,
                            metric=metric,
                            n=len(group),
                            status="complete"
                            if complete
                            else "partial"
                            if group
                            else "pending",
                            mean_pct=100 * scores[metric]["mean"] if group else None,
                            std_pct=100 * scores[metric]["std"]
                            if len(group) > 1
                            else None,
                            paper_pct=reference[metric],
                            paper_std_pct=refs.get(
                                (table, dataset, model, metric), (None, None)
                            )[1],
                            gap_pp=comparison.get(metric, {}).get("gap_pp"),
                            relative_error_pct=comparison.get(metric, {}).get(
                                "relative_error_pct"
                            ),
                        )
                    )
        with atomic_output(root / f"{study}.csv") as tmp:
            tmp.write_text(csv_text(rows))
    paired = []
    for study, (datasets, models) in STUDIES.items():
        baseline = A if study == "custom" else "DFCN"
        contrasts = [(m, baseline) for m in models if m != baseline]
        if study in ("main", "wiki"):
            contrasts.append((A, "K-Means"))
        elif study == "paper":
            contrasts.extend([(A, "Baseline-D"), (A, "Baseline-P")])
        elif study == "dual":
            contrasts.extend(
                [("Baseline-D", "Baseline-S"), ("Baseline-D", "Baseline-F")]
            )
        for dataset in datasets:
            for model, ref in contrasts:
                seeds = [
                    s
                    for s in SEEDS
                    if (dataset, model, s) in runs and (dataset, ref, s) in runs
                ]
                for metric in METRICS:
                    delta = [
                        100
                        * (
                            runs[dataset, model, s][metric]
                            - runs[dataset, ref, s][metric]
                        )
                        for s in seeds
                    ]
                    paired.append(
                        dict(
                            study=study,
                            dataset=dataset,
                            model=model,
                            reference=ref,
                            metric=metric,
                            n=len(delta),
                            seeds=" ".join(map(str, seeds)),
                            mean_change_pp=mean(delta) if delta else None,
                            std_change_pp=pstdev(delta) if len(delta) > 1 else None,
                            wins=sum(x > 0 for x in delta),
                            ties=sum(x == 0 for x in delta),
                        )
                    )
    with atomic_output(root / "pairs.csv") as tmp:
        tmp.write_text(csv_text(paired))


def main(argv=None):
    """Train the requested study, then refresh the summary tables.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        Path of <study>.csv for formal runs, None for smoke runs.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="main")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--smoke", action="store_true")
    logging = parser.add_mutually_exclusive_group()
    logging.add_argument("--no-wandb", action="store_true")
    logging.add_argument(
        "--wandb-online",
        action="store_true",
        help="Upload completed neural runs not yet synced online to W&B",
    )
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args(argv)
    allowed, models = STUDIES[args.study]
    datasets = args.datasets or (allowed[:1] if args.smoke else allowed)
    seeds = args.seeds or ((0,) if args.smoke else SEEDS)
    if (
        not set(datasets) <= set(allowed)
        or len(set(datasets)) != len(datasets)
        or len(set(seeds)) != len(seeds)
    ):
        parser.error("Choose distinct datasets and seeds from this study")
    root = args.output / "runs/smoke" if args.smoke else args.output
    if not args.summarize:
        for seed in seeds:
            for dataset in datasets:
                run_seed(
                    root,
                    dataset,
                    seed,
                    models,
                    args.device,
                    args.smoke,
                    not args.no_wandb,
                    online=args.wandb_online,
                )
                summarize(root, args.smoke)
    else:
        summarize(root, args.smoke)
    print("Saved", root, flush=True)
    return None if args.smoke else root / f"{args.study}.csv"


if __name__ == "__main__":
    main()
