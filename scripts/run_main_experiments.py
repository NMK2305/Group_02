"""Google Colab and terminal entry point for the independent Table 3 comparison.

Run without arguments for all six graphs and seeds 0–9. For example, use
--datasets dblp --seeds 0 --smoke --no-wandb to check the first matched pair.
The other Colab studies share this entry point and their initial checkpoints.
"""

import csv
import sys
from pathlib import Path


def show_accuracy(path):
    """Print coverage along with ACC and signed gaps for complete groups."""
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["metric"] == "acc"]
    print(f"{'Graph':<10} {'Model':<14} {'Seeds':>5} {'ACC %':>8} {'Gap pp':>8}")
    for row in rows:
        acc = f"{float(row['mean_pct']):.2f}" if row["mean_pct"] else "—"
        gap = f"{float(row['gap_pp']):+.2f}" if row["gap_pp"] else "—"
        print(
            f"{row['dataset']:<10} {row['model']:<14} {row['n']:>5} {acc:>8} {gap:>8}"
        )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.formal import main

    summary = main()
    if summary is not None:
        show_accuracy(summary)
