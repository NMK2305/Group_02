"""Check one matched DBLP factorial experiment and quantify each loss's effect."""

import argparse
import json
from dataclasses import asdict
from itertools import permutations
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from src.data import DATASETS
from src.data.download import atomic_output
from src.evaluate import aggregate_results
from src.metrics import METRICS
from src.stopping import csv_text
from src.train_dcrn import SINGLE_VIEW, VARIANTS, DCRNConfig

TERMS = ("sample", "feature", "propagation")
TWO_VIEW = {
    frozenset(active): name
    for name, active in VARIANTS.items()
    if name not in SINGLE_VIEW
}
ORDER = (
    "Baseline",
    "Baseline-P",
    "TwoView",
    "Baseline-S",
    "Baseline-F",
    "TwoView-P",
    "Baseline-D",
    "TwoView-S-P",
    "TwoView-F-P",
    "Baseline-P-D",
)


def validate(records, seed):
    """Require all ten fixed endpoints, a shared initialization and matched inputs."""
    runs = {}
    first_losses = {}
    sources = set()
    for r in records:
        name = r["variant"]
        if name not in ORDER or name in runs:
            raise ValueError(f"Unknown or repeated variant: {name}")
        cfg = DCRNConfig(variant=name)
        if (
            {"propagation_mode": "fused", "branch_weights": None, **r["config"]}
            != asdict(cfg)
            or r["epoch"] != cfg.epochs
            or r["seed"] != seed
            or r["smoke"]
            or r["dataset"] != "dblp"
            or r["dataset_sha256"] != DATASETS["dblp"].sha256
            or r["preprocessing"] != "pca50-full"
            or r["fusion"] != "node"
        ):
            raise ValueError(f"Unexpected DBLP settings for {name}")
        # The two original pilot records predate the source fingerprint.
        if "source_sha256" in r:
            sources.add(r["source_sha256"])
        if runs:
            ref = next(iter(runs.values()))
            for key in (
                "checkpoint_sha256",
                "architecture",
                "pretraining",
                "device",
                "torch_version",
            ):
                if r[key] != ref[key]:
                    raise ValueError(f"Mismatched {key} for {name}")
        aggregate_results([dict(seed=seed, **r["scores"])])
        losses = r["losses"]
        if set(losses) != {"total", "reconstruction", "kl", *VARIANTS[name]}:
            raise ValueError(f"Unexpected loss terms for {name}")
        for term, values in losses.items():
            if len(values) != cfg.epochs or not all(map(isfinite, values)):
                raise ValueError(f"Incomplete or invalid {term} for {name}")
            if term != "total":
                # Before the first optimizer step, every shared term must agree.
                key = (name in SINGLE_VIEW, term)
                if first_losses.setdefault(key, values[0]) != values[0]:
                    raise ValueError(f"Unmatched initial {term} for {name}")
        weights = {"propagation": cfg.gamma, "kl": cfg.kl_weight}
        for i, total in enumerate(losses["total"]):
            expected = sum(
                weights.get(k, 1) * v[i] for k, v in losses.items() if k != "total"
            )
            if not isclose(total, expected, rel_tol=1e-6):
                raise ValueError(f"Invalid total loss for {name}, epoch {i + 1}")
        runs[name] = r
    if len(sources) > 1:
        raise ValueError("Mismatched source fingerprints")
    if set(runs) != set(ORDER):
        raise ValueError(f"Missing variants: {sorted(set(ORDER) - set(runs))}")
    return runs


def comparisons(scores):
    """Return percentage-point differences for adding one term at a time."""

    def diff(a, b):
        return {f"{m}_pp": 100 * (scores[b][m] - scores[a][m]) for m in METRICS}

    yield dict(
        added="two_views",
        before="Baseline",
        after="TwoView",
        **diff("Baseline", "TwoView"),
    )
    yield dict(
        added="propagation",
        before="Baseline",
        after="Baseline-P",
        **diff("Baseline", "Baseline-P"),
    )
    for term in TERMS:
        for active, before in TWO_VIEW.items():
            if term not in active:
                after = TWO_VIEW[active | {term}]
                yield dict(
                    added=term, before=before, after=after, **diff(before, after)
                )


def decompose(scores):
    """Switch views first, then average over the six orders of adding losses.

    This allocates interactions among losses evenly. Contributions sum to
    the difference from clean DFCN to full DCRN for each metric.
    """
    yield dict(
        term="two_views",
        **{
            f"{m}_pp": 100 * (scores["TwoView"][m] - scores["Baseline"][m])
            for m in METRICS
        },
    )
    shifts = {term: [] for term in TERMS}
    for order in permutations(TERMS):
        active = frozenset()
        for term in order:
            a = scores[TWO_VIEW[active]]
            active = active | {term}
            b = scores[TWO_VIEW[active]]
            shifts[term].append({m: 100 * (b[m] - a[m]) for m in METRICS})
    for term, changes in shifts.items():
        yield dict(
            term=term, **{f"{m}_pp": mean(c[m] for c in changes) for m in METRICS}
        )


def main():
    """Read the per-seed JSONs under one or more run directories."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    records = (
        json.loads(path.read_text())
        for root in args.runs
        for path in root.rglob(f"seed-{args.seed}/*.json")
    )
    runs = validate(records, args.seed)
    scores = {name: runs[name]["scores"] for name in ORDER}
    endpoints = []
    for name in ORDER:
        r = runs[name]
        endpoints.append(
            dict(
                dataset=r["dataset"],
                dataset_sha256=r["dataset_sha256"],
                seed=args.seed,
                epoch=r["epoch"],
                variant=name,
                views=1 if name in SINGLE_VIEW else 2,
                **{k: int(k in VARIANTS[name]) for k in TERMS},
                **scores[name],
                checkpoint_sha256=r["checkpoint_sha256"],
                source_sha256=r.get("source_sha256"),
                wandb_id=r.get("wandb_id"),
            )
        )
    for suffix, rows in (
        ("", endpoints),
        ("_contrasts", list(comparisons(scores))),
        ("_contributions", list(decompose(scores))),
    ):
        report = csv_text(rows)
        with atomic_output(args.output / f"dcrn_dblp_ablation{suffix}.csv") as tmp:
            tmp.write_text(report)
        print(report)


if __name__ == "__main__":
    main()
