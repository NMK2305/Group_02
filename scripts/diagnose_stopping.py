"""Run paired J4 stopping comparisons from the repository root."""

import argparse
from pathlib import Path

import torch

from src.data import DATASETS
from src.diagnostics import DEFAULT_OUTPUT
from src.stopping import (
    cohort_summary,
    csv_text,
    log_stopping,
    run_stopping,
    selection_rows,
    trace_rows,
)


def export_results(trials, directory):
    """Write per-policy outcomes, label-free traces and summary tables to directory."""
    summary = cohort_summary(trials)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("dfcn_stopping.csv", selection_rows(trials)),
        ("dfcn_stopping_checks.csv", trace_rows(trials)),
        ("dfcn_stopping_summary.csv", summary),
    ):
        (directory / filename).write_text(csv_text(rows))
    return summary


def main():
    """Train each seed once, optionally tracking results on W&B."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="dblp")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--offline", action="store_true", help="Require the cached graph"
    )
    parser.add_argument(
        "--wandb", choices=["disabled", "offline", "online"], default="disabled"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.threads < 1 or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Expected positive thread count and unsigned 32-bit seeds")
    if args.offline and args.wandb == "online":
        parser.error("Use offline W&B logging with --offline")
    torch.set_num_threads(args.threads)
    trials = []
    for seed in dict.fromkeys(args.seeds):
        trial = run_stopping(
            args.dataset,
            seed,
            device=args.device,
            smoke=args.smoke,
            offline=args.offline,
            output=args.output,
        )
        if args.wandb != "disabled":
            trial["wandb_id"] = log_stopping(trial, mode=args.wandb)
        trials.append(trial)
        print(seed, trial["choices"], flush=True)
    directory = args.output / "stopping" / trials[0]["mode"] / args.dataset
    for row in export_results(trials, directory):
        print(row["group"], row["strategy"], row["raw_acc_mean_pct"])


if __name__ == "__main__":
    main()
