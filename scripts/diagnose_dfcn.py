"""Run from the repository root with python -m scripts.diagnose_dfcn."""

import argparse
import csv
from pathlib import Path

import torch

from src.data import DATASETS
from src.diagnostics import (
    DEFAULT_OUTPUT,
    PLAN,
    acm_summary,
    center_summary,
    comparison_row,
    log_diagnostic,
    refresh_summary,
    run_diagnostics,
    study_variants,
    summary_csv,
)


def main():
    """Run selected paired comparisons, persisting each completed trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="dblp")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument(
        "--center-study",
        action="store_true",
        help="Cross raw/L2 center initialization and raw/L2 Student-t assignments",
    )
    studies.add_argument(
        "--refresh-study",
        action="store_true",
        help="Compare J's target refresh intervals against a frozen target",
    )
    parser.add_argument("--threads", type=int, help="Set PyTorch CPU threads")
    parser.add_argument(
        "--variants",
        choices=PLAN["variants"] | PLAN["center_variants"] | PLAN["refresh_intervals"],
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
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    options = study_variants(
        center_study=args.center_study, refresh_study=args.refresh_study
    )
    if args.variants and set(args.variants) - options.keys():
        parser.error(f"Choose variants from {list(options)} for this study.")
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
            center_study=args.center_study,
            refresh_study=args.refresh_study,
        ):
            print(comparison_row(result), flush=True)
            if args.wandb != "disabled":
                result["wandb_id"] = log_diagnostic(
                    result, mode=args.wandb, project=args.project
                )
            if args.csv:
                records.append(result)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        args.csv.write_text(summary_csv(records))
        codes = {r["variant"] for r in records}
        if (
            args.refresh_study
            and args.dataset == "acm"
            and codes == {"J1", "J4"}
            and not args.smoke
        ):
            rows = acm_summary(records)
        elif (args.center_study or args.refresh_study) and codes == set(options):
            rows = (
                refresh_summary(records)
                if args.refresh_study
                else center_summary(records)
            )
        else:
            return
        path = args.csv.with_name(f"{args.csv.stem}_summary.csv")
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
