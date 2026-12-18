"""Export formal summary tables to W&B (offline by default, optional online upload)."""

import argparse
import csv
import json
import os
from pathlib import Path

from scripts.formal import DEFAULT, FROZEN, STUDIES, summarize
from scripts.run_dcrn import WANDB_ENTITY, WANDB_PROJECT
from src.data.download import atomic_output
from src.diagnostics import _digest


def table(path):
    """Read a summary CSV as a W&B table, keeping text columns as text.

    Args:
        path: CSV file written by scripts.formal.

    Returns:
        wandb.Table with numeric columns converted to float.
    """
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


def main(argv=None):
    """Rebuild the summary tables and upload them to W&B as one run.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        None.

    Raises:
        ValueError: If online upload is requested without WANDB_API_KEY.
    """
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument(
        "--wandb-online",
        action="store_true",
        help="Upload the formal summary tables online to W&B",
    )
    args = parser.parse_args(argv)
    if args.wandb_online and not os.environ.get("WANDB_API_KEY", "").strip():
        raise ValueError("Online snapshot upload requires WANDB_API_KEY")
    root = args.output
    summarize(root)
    paths = [
        root / f"{name}.csv" for name in (*STUDIES, "pairs", "endpoints", "attributes")
    ]
    hashes = {path.name: _digest(path) for path in paths if path.exists()}
    project = os.environ.get("WANDB_PROJECT", "").strip() or WANDB_PROJECT
    entity = (
        os.environ.get("WANDB_ENTITY", "").strip() or WANDB_ENTITY
        if args.wandb_online
        else None
    )
    mode = "online" if args.wandb_online else "offline"
    with wandb.init(
        project=project,
        entity=entity,
        group="formal",
        name="DCRN-A coverage",
        mode=mode,
        save_code=False,
        config=dict(source=FROZEN, sha256=hashes),
    ) as run:
        run.log({path.stem: table(path) for path in paths if path.name in hashes})
        receipt = dict(
            project=project,
            mode=mode,
            run_id=run.id,
            sha256=hashes,
            **(dict(entity=entity) if entity else {}),
        )
    with atomic_output(root / "tracking.json") as tmp:
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    main()
