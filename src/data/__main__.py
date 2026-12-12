"""Prepare and verify datasets via python -m src.data."""

import argparse
import sys
import warnings
from pathlib import Path

from .dataset import load_dataset
from .download import DATASETS, DEFAULT_ROOT


def main() -> int:
    """Prepare the selected graphs, returning nonzero if any fail validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", type=str.lower, choices=[*DATASETS, "all"])
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="Data directory"
    )
    parser.add_argument("--offline", action="store_true", help="Require local archives")
    parser.add_argument(
        "--refresh", action="store_true", help="Rebuild processed caches"
    )
    parser.add_argument(
        "--strict-paper", action="store_true", help="Fail on Table 2 discrepancies"
    )
    args = parser.parse_args()
    failed = False
    print("Dataset    Nodes  Features   Edges  Classes  Table 2 edges", flush=True)
    for name in DATASETS if "all" in args.names else dict.fromkeys(args.names):
        try:
            with warnings.catch_warnings(record=True) as notices:
                graph = load_dataset(
                    name,
                    root=args.root,
                    offline=args.offline,
                    refresh=args.refresh,
                    strict_paper=args.strict_paper,
                )
            for notice in notices:
                print(f"Warning: {notice.message}", file=sys.stderr)
        except (ValueError, OSError) as exc:
            print(f"{name}: {str(exc).removeprefix(name + ': ')}", file=sys.stderr)
            failed = True
            continue
        n, d = graph.features.shape
        print(
            f"{name:9} {n:6} {d:9} {graph.edges:7} {graph.spec.classes:8} "
            f"{graph.spec.paper_edges or '—':>14}",
            flush=True,
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
