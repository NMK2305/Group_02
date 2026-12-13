"""Run from the repository root with python -m scripts.diagnose_dfcn."""

import argparse
from pathlib import Path

import torch

from src.data import DATASETS
from src.diagnostics import (
    DEFAULT_OUTPUT,
    PLAN,
    comparison_row,
    log_diagnostic,
    run_diagnostics,
    summary_csv,
)


def main():
    """Run selected paired comparisons, persisting each completed trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="dblp")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--variants",
        choices=PLAN["variants"],
        nargs="+",
        help="B is always included as the normalized readout of A",
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--smoke", action="store_true", help="One epoch per stage")
    parser.add_argument(
        "--offline", action="store_true", help="Require cached datasets"
    )
    parser.add_argument(
        "--wandb", choices=["disabled", "offline", "online"], default="disabled"
    )
    parser.add_argument("--project", default="dcrn-reproduction")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--csv", type=Path, help="Write observed scores and gradients")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA unavailable. Use the GPU notebook on a CUDA machine or select cpu."
        )
    if args.offline and args.wandb == "online":
        parser.error("Use offline W&B logging with --offline.")
    records = []
    for seed in dict.fromkeys(args.seeds):
        for result in run_diagnostics(
            args.dataset,
            seed,
            variants=args.variants,
            device=args.device,
            output=args.output,
            smoke=args.smoke,
            offline=args.offline,
        ):
            print(comparison_row(result), flush=True)
            if args.csv:
                records.append(result)
            if args.wandb != "disabled":
                log_diagnostic(result, mode=args.wandb, project=args.project)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        args.csv.write_text(summary_csv(records))


if __name__ == "__main__":
    main()
