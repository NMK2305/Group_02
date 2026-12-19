"""Validate a Colab dataset archive before adding its endpoints to the local study."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.table3_report import audit
from baselines.train import READOUTS
from scripts.table3_run import DATASETS, OUTPUT, digest


def collect(archive, dataset, root):
    """Require exactly 110 pairs of metrics and arrays, validated against local data."""
    expected = {
        f"{dataset}/{seed}/{name}.{ext}"
        for seed in range(10)
        for name in READOUTS
        for ext in ("npz", "json")
    }
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with ZipFile(archive) as z:
            if len(z.namelist()) != len(expected) or set(z.namelist()) != expected:
                raise ValueError("Unexpected, duplicate or missing run files")
            z.extractall(stage / "formal")
        data, _ = audit(stage)
        if len(data) != 290:
            raise ValueError("Incomplete collection")
        dest = root / "formal" / dataset
        for name in sorted(expected, reverse=True):
            source = stage / "formal" / name
            target = root / "formal" / name
            if target.exists() and digest(source) != digest(target):
                raise ValueError(f"Conflicting results for {name}")
        # Tracking may have already created W&B receipts for the CPU controls.
        for source in sorted((stage / "formal" / dataset).glob("*/*"), reverse=True):
            target = dest / source.relative_to(stage / "formal" / dataset)
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.exists():
                source.rename(target)
        print("Verified and collected", dataset, 110, "endpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    collect(args.archive, args.dataset, args.root)
