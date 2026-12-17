"""Build a private, offline Kaggle input for the frozen DCRN experiments."""

import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.formal import DEFAULT, FROZEN, STUDIES
from scripts.run_dcrn import source_digest
from src.data import DATASETS
from src.data.download import PROJECT, atomic_output, download

DESTINATION = PROJECT / "dist/DCRN-Kaggle.zip"


def build(destination: Path = DESTINATION):
    """Write verified code, benchmark bytes and review tables to a private ZIP."""
    if source_digest() != FROZEN:
        raise ValueError("Source differs from the frozen implementation")
    paths = [
        *(PROJECT / "src").rglob("*.py"),
        *(
            PROJECT / "scripts" / f"{name}.py"
            for name in (
                "formal",
                "run_dcrn",
                "attribute_control",
                "tracking_snapshot",
                "validate_dblp",
                "diagnose_revised_dblp",
            )
        ),
        PROJECT / "notebooks/01_main_experiments.py",
        PROJECT / "configs/datasets.json",
        PROJECT / "configs/dfcn_diagnostics.json",
        PROJECT / "configs/dfcn_stopping.json",
        PROJECT / "configs/paper_scores.csv",
        *(DEFAULT / f"{name}.csv" for name in (*STUDIES, "pairs")),
        *(download(spec, offline=True) for spec in DATASETS.values()),
    ]
    hashes = {}
    manifest = {
        "source_sha256": FROZEN,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True
        ).strip(),
        "sha256": hashes,
    }
    with atomic_output(destination) as tmp:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
            for path in sorted(paths):
                if path.is_symlink() or not path.resolve().is_relative_to(PROJECT):
                    raise ValueError(f"Unexpected path {path}")
                name = path.relative_to(PROJECT).as_posix()
                data = path.read_bytes()
                hashes[name] = hashlib.sha256(data).hexdigest()
                # Preserve nested archives byte for byte if the outer ZIP is expanded.
                storage = name + ".bin" if name.startswith("data/raw/") else name
                archive.writestr(storage, data)
            archive.writestr("dcrn-kaggle.json", json.dumps(manifest, indent=2))
        with ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Kaggle ZIP integrity check failed")
    return destination


if __name__ == "__main__":
    print(build())
