"""Validate paired propagation sweeps and summarize the 400-update endpoints."""

import argparse
import json
from dataclasses import asdict, replace
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, pstdev

from scripts.run_dcrn import LEARNING_RATES, branch_weights
from src.data import DATASETS
from src.data.download import atomic_output
from src.evaluate import aggregate_results
from src.metrics import METRICS
from src.stopping import csv_text
from src.train import revised_dblp
from src.train_dcrn import DCRNConfig

PILOT = 3
GAMMAS = (0, 1, 10, 100, 500, 1000)
PROBES = (1, 5, 10, 25, 50, 100, 150, 200, 250, 300, 350, 400)
TERMS = ("reconstruction", "kl", "sample", "feature", "propagation")


def check_history(record, config, probes):
    """Check the objective and the raw-to-weighted gradient conversion."""
    losses = record["losses"]
    if set(losses) != {"total", *TERMS} or any(
        len(v) != config.epochs or not all(map(isfinite, v)) for v in losses.values()
    ):
        raise ValueError("Missing or invalid loss history")
    weights = dict(kl=config.kl_weight, propagation=config.gamma)
    for i, total in enumerate(losses["total"]):
        expected = sum(weights.get(k, 1) * losses[k][i] for k in TERMS)
        if not isclose(total, expected, rel_tol=1e-6):
            raise ValueError(f"Incorrect weighted loss at epoch {i + 1}")
    snapshots = record["gradients"]
    if tuple(g["epoch"] for g in snapshots) != probes:
        raise ValueError("Incomplete gradient schedule")
    for g in snapshots:
        for k in TERMS:
            raw = g[f"raw_{k}"]
            if not (
                isfinite(raw)
                and raw >= 0
                and isclose(g[f"weighted_{k}"], raw * weights.get(k, 1))
            ):
                raise ValueError(f"Invalid gradient for {k}")
        p, other = g["weighted_propagation"], g["other_norm"]
        cosine = g["propagation_cosine"]
        if (
            not isfinite(other)
            or other <= 0
            or not isclose(g["propagation_ratio"], p / other)
        ):
            raise ValueError("Invalid propagation ratio")
        if (p == 0 and cosine is not None) or (
            p > 0 and (cosine is None or abs(cosine) > 1 + 1e-9)
        ):
            raise ValueError("Invalid propagation cosine")
        squared = other**2 + p**2 + 2 * other * p * (cosine or 0)
        if g["total_norm"] < 0 or not isclose(
            g["total_norm"] ** 2, squared, rel_tol=1e-7, abs_tol=1e-12
        ):
            raise ValueError("Inconsistent combined gradient")


def validate(
    records,
    dataset,
    seeds,
    gammas,
    probes=(),
    *,
    correlation_mode="fused",
    propagation_mode="fused",
):
    """Require one matched, complete grid of full DCRN runs per dataset."""
    spec = DATASETS[dataset]
    base, options = revised_dblp(spec.nodes)
    pretrain = asdict(replace(base, finetune_epochs=0, normalization="symmetric"))
    architecture = json.loads(json.dumps(options))
    architecture.update(
        input_dim=50 if dataset == "dblp" else spec.features,
        n_clusters=spec.classes,
        latent_dim=20,
    )
    expected = {(s, g) for s in seeds for g in gammas}
    runs, starts = {}, {}
    sources = set()
    for r in records:
        seed, gamma = key = (r["seed"], r["gamma"])
        if key not in expected or key in runs:
            raise ValueError(f"Repeated or unexpected seed and gamma {key}")
        cfg = DCRNConfig(
            gamma=gamma,
            lr=LEARNING_RATES[dataset],
            propagation_mode=propagation_mode,
            branch_weights=branch_weights(dataset)
            if correlation_mode == "branches"
            else None,
        )
        # The original gamma study predates the placement options.
        saved = {"propagation_mode": "fused", "branch_weights": None, **r["config"]}
        if (
            r["dataset"] != dataset
            or r["dataset_sha256"] != spec.sha256
            or r["smoke"]
            or r["epoch"] != cfg.epochs
            or r["variant"] != cfg.variant
            or saved != json.loads(json.dumps(asdict(cfg)))
            or r.get("correlation_mode", "fused") != correlation_mode
            or r.get("propagation_mode", "fused") != propagation_mode
            or r["pretraining"] != pretrain
            or r["preprocessing"] != ("pca50-full" if dataset == "dblp" else "raw")
            or r["fusion"] != "node"
            or r["readout_k"] != spec.classes
            or any(r["architecture"].get(k) != v for k, v in architecture.items())
        ):
            raise ValueError(f"Unexpected training configuration for {key}")
        # Allow reuse of the fully probed pilot pair in a ten-seed analysis.
        schedule = (
            PROBES
            if not probes and seed == PILOT and dataset == "dblp" and r["gradients"]
            else probes
        )
        check_history(r, cfg, schedule)
        aggregate_results([dict(seed=seed, **r["scores"])])
        initial = (r["checkpoint_sha256"], [r["losses"][k][0] for k in TERMS])
        checkpoint, first = starts.setdefault(seed, initial)
        # CUDA sparse reductions can vary slightly even with identical inputs.
        tolerance = 1e-5 if r["device"] == "cuda" else 0.0
        if checkpoint != initial[0] or any(
            not isclose(a, b, rel_tol=tolerance)
            for a, b in zip(first, initial[1], strict=True)
        ):
            raise ValueError(f"Mismatched initialization for seed {seed}")
        sources.add(
            (
                r["device"],
                r["torch_version"],
                r["source_sha256"],
                json.dumps(r["architecture"], sort_keys=True),
            )
        )
        runs[key] = r
    if expected - runs.keys():
        raise ValueError(f"Missing endpoints: {sorted(expected - runs.keys())}")
    if len(sources) != 1:
        raise ValueError("Mismatched device, code or architecture")
    return runs


def summarize(runs, seeds, gammas, *, reference=1000):
    """Report scores and paired changes from the reference weight in points."""
    for gamma in gammas:
        for metric in METRICS:
            scores = [100 * runs[s, gamma]["scores"][metric] for s in seeds]
            deltas = [
                v - 100 * runs[s, reference]["scores"][metric]
                for s, v in zip(seeds, scores, strict=True)
            ]
            yield dict(
                gamma=gamma,
                metric=metric,
                n=len(seeds),
                mean_pct=mean(scores),
                std_pct=pstdev(scores),
                **{f"change_vs_{reference}_pp": mean(deltas)},
                change_std_pp=pstdev(deltas),
                wins=sum(d > 0 for d in deltas),
                ties=sum(d == 0 for d in deltas),
            )


def paired_effects(runs, seeds):
    """Change from disabling propagation to enabling it at 1,000 for each seed."""
    for seed in seeds:
        off, on = (runs[seed, gamma]["scores"] for gamma in (0, 1000))
        yield dict(
            seed=seed,
            acc_off_pct=100 * off["acc"],
            acc_on_pct=100 * on["acc"],
            **{
                f"{metric}_on_minus_off_pp": 100 * (on[metric] - off[metric])
                for metric in METRICS
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--study",
        choices=["pilot", "validation", "transfer", "transfer_pilot"],
        default="pilot",
    )
    parser.add_argument(
        "--candidate",
        type=int,
        choices=GAMMAS[1:-1],
        help="Optional third weight for validation and transfer",
    )
    parser.add_argument(
        "--propagation-mode", choices=("fused", "layers"), default="fused"
    )
    parser.add_argument(
        "--correlation-mode", choices=("fused", "branches"), default="fused"
    )
    args = parser.parse_args()
    pilot = args.study == "pilot"
    if pilot and args.candidate is not None:
        parser.error("The pilot always uses all six gamma settings")
    dataset = "acm" if args.study.startswith("transfer") else "dblp"
    count = 3 if args.study == "transfer_pilot" else 10
    seeds = (PILOT,) if pilot else tuple(range(count))
    weights = (0, args.candidate, 1000) if args.candidate else (0, 1000)
    gammas = GAMMAS if pilot else weights
    records = (
        json.loads(path.read_text())
        for folder in args.runs
        for path in folder.rglob("Baseline-P-D.json")
    )
    runs = validate(
        records,
        dataset,
        seeds,
        gammas,
        PROBES if pilot else (),
        correlation_mode=args.correlation_mode,
        propagation_mode=args.propagation_mode,
    )
    endpoints, gradients = [], []
    for (seed, gamma), r in sorted(runs.items()):
        endpoints.append(
            dict(
                dataset=dataset,
                seed=seed,
                gamma=gamma,
                epoch=r["epoch"],
                **r["scores"],
                device=r["device"],
                dataset_sha256=r["dataset_sha256"],
                checkpoint_sha256=r["checkpoint_sha256"],
                source_sha256=r["source_sha256"],
                wandb_id=r.get("wandb_id"),
            )
        )
        gradients.extend(dict(seed=seed, gamma=gamma, **g) for g in r["gradients"])
    name = f"dcrn_{dataset}_gamma"
    if (args.correlation_mode, args.propagation_mode) != ("fused", "fused"):
        name += f"_{args.correlation_mode}_{args.propagation_mode}"
    if not pilot:
        name += f"_{args.study}"
    tables = {"": endpoints}
    if pilot:
        tables["_gradients"] = gradients
    else:
        # With layer-wise propagation the question is how much enabling
        # the penalty adds. Keep the paper reference for the fused study.
        reference = 0 if args.propagation_mode == "layers" else 1000
        tables["_summary"] = list(summarize(runs, seeds, gammas, reference=reference))
        if args.propagation_mode == "layers":
            tables["_paired"] = list(paired_effects(runs, seeds))
        if dataset == "dblp":
            tables["_excluding_pilot"] = list(
                summarize(
                    runs, [s for s in seeds if s != PILOT], gammas, reference=reference
                )
            )
    for suffix, rows in tables.items():
        path = args.output / f"{name}{suffix}.csv"
        with atomic_output(path) as tmp:
            tmp.write_text(csv_text(rows))
        print(path)


if __name__ == "__main__":
    main()
