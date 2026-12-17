"""Prepare offline W&B tables for the current formal snapshot. No sync."""

import argparse
import csv
import json
from pathlib import Path

from scripts.formal import DEFAULT, FROZEN, STUDIES, summarize
from src.data.download import atomic_output
from src.diagnostics import _digest


def table(path):
    import wandb

    with path.open() as stream:
        raw = csv.reader(stream)
        columns = next(raw)
        text = {
            "dataset",
            "model",
            "study",
            "metric",
            "status",
            "reference",
            "seeds",
            "source",
            "device",
            "dataset_sha256",
            "checkpoint_sha256",
            "torch_version",
            "wandb_id",
            "git_head",
        }
        data = [
            [
                None if not v else v if key in text else float(v)
                for key, v in zip(columns, row, strict=True)
            ]
            for row in raw
        ]
    return wandb.Table(columns=columns, data=data)


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    root = parser.parse_args().output
    summarize(root)
    paths = [
        root / f"{name}.csv" for name in (*STUDIES, "pairs", "endpoints", "attributes")
    ]
    hashes = {path.name: _digest(path) for path in paths if path.exists()}
    project = "dcrn-reproduction"
    with wandb.init(
        project=project,
        group="formal",
        name="DCRN-A coverage",
        mode="offline",
        save_code=False,
        config=dict(source=FROZEN, sha256=hashes),
    ) as run:
        run.log({path.stem: table(path) for path in paths if path.name in hashes})
        receipt = dict(project=project, mode="offline", run_id=run.id, sha256=hashes)
    with atomic_output(root / "tracking.json") as tmp:
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
