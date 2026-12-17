"""Build a local, offline-data Colab archive from a positive list of project files."""

import csv
import hashlib
import json
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.dblp_gap import trial_paths
from scripts.formal import DEFAULT, FROZEN, endpoint, folder, read_runs
from scripts.run_dcrn import source_digest
from src.data import DATASETS
from src.data.download import PROJECT, atomic_output, download


def main():
    if source_digest() != FROZEN:
        raise ValueError("Source differs from the frozen implementation")
    paths = {
        PROJECT / name
        for name in (
            "README.md",
            "pyproject.toml",
            "uv.lock",
            "requirements.txt",
            "notebooks/01_main_experiments.py",
            "configs/datasets.json",
            "configs/paper_scores.csv",
        )
    }
    for pattern in (
        "src/**/*.py",
        "scripts/*.py",
        "configs/*.json",
        "docs/*.md",
        "tests/*.py",
        "notebooks/0[1-9]_*.ipynb",
        "results/formal/*.csv",
        "results/summaries/*.csv",
        "paper/DCRN.pdf",
    ):
        paths.update(PROJECT.glob(pattern))
    paths.update(download(spec, offline=True) for spec in DATASETS.values())
    # Include completed trajectories for audit, never checkpoints or W&B directories.
    # Package the exported tables' fixed snapshot, even if a later seed finishes during export.
    table = DEFAULT / "endpoints.csv"
    if table.exists():
        runs = read_runs(DEFAULT, False)
        with table.open() as stream:
            for row in csv.DictReader(stream):
                key = row["dataset"], row["model"], int(row["seed"])
                if {k: str(v) for k, v in runs[key].items()} != row:
                    raise ValueError(f"Endpoint changed for {key}")
                paths.add(endpoint(folder(DEFAULT, key[0], key[2]), key[1]))
    historical = list(trial_paths(PROJECT / "results/dfcn_diagnostics/dcrn_gamma"))
    if all(p.exists() for p in historical):
        paths.update(historical)
    tracking = DEFAULT / "tracking.json"
    if tracking.exists():
        hashes = json.loads(tracking.read_text())["sha256"]
        if all(
            hashlib.sha256((DEFAULT / name).read_bytes()).hexdigest() == digest
            for name, digest in hashes.items()
        ):
            paths.add(tracking)
    manifest = dict(
        source_sha256=FROZEN,
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True
        ).strip(),
        sha256={},
    )
    dest = PROJECT / "dist/DCRN-Colab.zip"
    with atomic_output(dest) as tmp:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as bundle:
            for path in sorted(paths):
                if path.is_symlink() or not path.resolve().is_relative_to(PROJECT):
                    raise ValueError(f"Unexpected path {path}")
                name = path.relative_to(PROJECT).as_posix()
                data = path.read_bytes()
                manifest["sha256"][name] = hashlib.sha256(data).hexdigest()
                bundle.writestr(name, data)
            bundle.writestr("snapshot.json", json.dumps(manifest, indent=2) + "\n")
        with ZipFile(tmp) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("Archive integrity check failed")
    print(dest, len(paths), "files")


if __name__ == "__main__":
    main()
