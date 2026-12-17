"""Audit the prior propagation study against Table 4 without pooling revisions."""

import json
from statistics import mean, pstdev
from pathlib import Path

from scripts.analyze_dcrn_gamma import TERMS, validate
from src.data.download import PROJECT, atomic_output
from src.stopping import csv_text


def trial_paths(directory: Path):
    """The pilot and validation pairs used different on-disk layouts."""
    for seed in range(10):
        for gamma in (0, 1000):
            if seed == 3:
                path = directory / f"gamma-{gamma}" / "seed-3"
            else:
                path = (
                    directory
                    / f"validation-{seed}"
                    / f"seed-{seed}"
                    / f"gamma-{gamma}.0"
                )
            yield path / "Baseline-P-D.json"


def audit(directory: Path):
    trials = [json.loads(p.read_text()) for p in trial_paths(directory)]
    runs = validate(trials, "dblp", range(10), (0, 1000))
    rows = []
    for seed in range(10):
        a, b = runs[seed, 1000], runs[seed, 0]
        row = dict(
            seed=seed,
            pilot=seed == 3,
            checkpoint_sha256=a["checkpoint_sha256"],
            source_sha256=a["source_sha256"],
            wandb_a=a["wandb_id"],
            wandb_b=b["wandb_id"],
            acc_a_pct=100 * a["scores"]["acc"],
            acc_b_pct=100 * b["scores"]["acc"],
            propagation_effect_pp=100 * (a["scores"]["acc"] - b["scores"]["acc"]),
        )
        # The last loss is measured on noisy inputs before the last update.
        for k in TERMS:
            row[k + "_a"] = a["losses"][k][-1]
            row[k + "_b"] = b["losses"][k][-1]
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = audit(PROJECT / "results/dfcn_diagnostics/dcrn_gamma")
    with atomic_output(PROJECT / "results/formal/dblp_gap.csv") as tmp:
        tmp.write_text(csv_text(rows))
    for key in list(rows[0])[6:]:
        values = [r[key] for r in rows]
        print(key, mean(values), pstdev(values))
    for key in TERMS:
        print(key, "A < B", sum(r[key + "_a"] < r[key + "_b"] for r in rows))
