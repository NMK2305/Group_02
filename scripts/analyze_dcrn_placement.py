"""Check the six paired DBLP loss placements and export endpoints and probes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from scripts.analyze_dcrn_gamma import PILOT, PROBES, TERMS, check_history
from scripts.analyze_dcrn_gamma import validate as validate_controls
from scripts.run_dcrn import branch_weights
from src.data.download import atomic_output
from src.evaluate import aggregate_results
from src.stopping import csv_text
from src.train_dcrn import DCRNConfig

# The zero-weight controls still measure the raw fused propagation loss.
DESIGN = {
    "A": ("fused", "fused", 1000),
    "B": ("fused", "fused", 0),
    "C": ("fused", "layers", 1000),
    "D": ("branches", "fused", 1000),
    "E": ("branches", "layers", 1000),
    "F": ("branches", "fused", 0),
}


def validate(runs):
    """Require matching checkpoints, input pipelines and initial shared losses."""
    if runs.keys() != DESIGN.keys():
        raise ValueError("Expected experiments A through F")
    validate_controls([runs["A"], runs["B"]], "dblp", (PILOT,), (0, 1000), PROBES)
    baseline = runs["A"]
    shared = (
        "dataset",
        "dataset_sha256",
        "seed",
        "preprocessing",
        "pretraining",
        "checkpoint_sha256",
        "architecture",
        "device",
        "torch_version",
        "source_sha256",
        "variant",
        "epoch",
        "smoke",
        "fusion",
        "readout_k",
    )
    initial = {}
    for label, (correlation, propagation, gamma) in DESIGN.items():
        r = runs[label]
        cfg = DCRNConfig(
            gamma=gamma,
            propagation_mode=propagation,
            branch_weights=branch_weights("dblp")
            if correlation == "branches"
            else None,
        )
        if (
            any(r[k] != baseline[k] for k in shared)
            or r["config"] != json.loads(json.dumps(asdict(cfg)))
            or r["gamma"] != gamma
            or r["correlation_mode"] != correlation
            or r["propagation_mode"] != propagation
        ):
            raise ValueError(f"Mismatched configuration or checkpoint for {label}")
        check_history(r, cfg, PROBES)
        aggregate_results([dict(seed=PILOT, **r["scores"])])
        # Before update 1 only the affected terms can differ. Check their raw
        # gradients too, so a detached or incorrectly routed loss cannot pass.
        placement = {
            "sample": correlation,
            "feature": correlation,
            "propagation": propagation,
        }
        for term in TERMS:
            key = (term, placement.get(term))
            value = (r["losses"][term][0], r["gradients"][0][f"raw_{term}"])
            if initial.setdefault(key, value) != value:
                raise ValueError(f"Unmatched initial {term} in {label}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs",
        type=Path,
        required=True,
        help="Directory with subdirectories A through F",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    runs = {}
    for label in DESIGN:
        folder = args.runs / label
        runs[label] = json.loads(
            (folder / f"seed-{PILOT}" / "Baseline-P-D.json").read_text()
        )
    validate(runs)
    endpoints, probes = [], []
    for label, (correlation, propagation, gamma) in DESIGN.items():
        r = runs[label]
        endpoints.append(
            dict(
                experiment=label,
                dataset=r["dataset"],
                seed=PILOT,
                epoch=r["epoch"],
                correlation=correlation,
                propagation=propagation if gamma else "disabled",
                gamma=gamma,
                **r["scores"],
                dataset_sha256=r["dataset_sha256"],
                checkpoint_sha256=r["checkpoint_sha256"],
                source_sha256=r["source_sha256"],
                wandb_id=r.get("wandb_id"),
            )
        )
        probes.extend(dict(experiment=label, **g) for g in r["gradients"])
    for suffix, rows in (("", endpoints), ("_gradients", probes)):
        path = args.output / f"dcrn_dblp_placement{suffix}.csv"
        with atomic_output(path) as tmp:
            tmp.write_text(csv_text(rows))
        print(path)


if __name__ == "__main__":
    main()
