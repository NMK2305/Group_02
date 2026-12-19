"""Package the runnable project and public measurements without runtime state."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.build_notebooks import BOOKS, ROOT, refresh

DESTINATION = ROOT / "dist/graph_clustering_reproduction.zip"


def inputs(offline):
    """Restrict inclusion to project sources, configuration and published tables."""
    paths = {
        ROOT / f
        for f in (
            "README.md",
            ".gitignore",
            ".python-version",
            "pyproject.toml",
            "requirements.txt",
            "uv.lock",
            "paper/DCRN.pdf",
            "results/report/wiki_accuracy_figure.png",
            "results/report/wiki_shared_accuracy.png",
        )
    }
    paths.update(ROOT / "notebooks" / (book + ".ipynb") for book in BOOKS)
    for pattern in (
        "src/**/*.py",
        "scripts/*.py",
        "baselines/*.py",
        "tests/*.py",
        "configs/*.csv",
        "configs/*.json",
        "docs/*.md",
        "results/report/*.csv",
        "results/report/README.md",
        "results/formal/*.csv",
        "results/summaries/*.csv",
        "results/table3/**/*.csv",
        "results/table3/**/*.json",
    ):
        paths.update(ROOT.glob(pattern))
    if offline:
        from src.data import DATASETS
        from src.data.download import download
        from scripts.amap_gap import WEIGHT_SHA

        paths.update(download(spec, offline=True) for spec in DATASETS.values())
        weights = ROOT / "data/weights/amap_pretrain.pkl"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHT_SHA:
            raise ValueError("Expected the verified public AMAP checkpoint")
        paths.add(weights)
    return paths


def build(destination=DESTINATION, offline=False):
    refresh(check=True)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    temp = destination.with_suffix(".partial")
    hashes = {}
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for path in sorted(inputs(offline)):
            if path.is_symlink() or path.resolve() != path:
                raise ValueError(f"Unexpected source {path.name}")
            filename = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            hashes[filename] = hashlib.sha256(content).hexdigest()
            archive.writestr(filename, content)
        archive.writestr("checksums.json", json.dumps(hashes, indent=2) + "\n")
    with ZipFile(temp) as archive:
        for name, digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Incorrect contents for {name}")
    temp.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Include locally verified datasets and published AMAP weights",
    )
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    print(build(**vars(parser.parse_args())))
