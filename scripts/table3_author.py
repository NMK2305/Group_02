"""Run the pristine upstream CLI in isolation and parse its printed validation scores."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import sklearn
import torch

from src.data import DATASETS
from src.data.download import PROJECT, atomic_output, download
from src.stopping import csv_text

PIN = "189f6f389a3e4f13d4b855b0d1035560238ecbf8"
SUPPORTED = ("dblp", "acm", "cite", "amap")
METRICS = ("acc", "nmi", "ari", "macro_f1")


def reference(repo, dataset, seed, output):
    """Use the authors' unedited program, parameters and shipped weights on pinned NPY data."""
    repo = repo.resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Expected a pristine checkout at the pinned revision")
    weight = repo / "model_pretrain" / f"{dataset}_pretrain.pkl"
    spec = DATASETS[dataset]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "model_pretrain").symlink_to(
            repo / "model_pretrain", target_is_directory=True
        )
        dest = work / "dataset" / dataset
        dest.mkdir(parents=True)
        prefix = "citeseer/citeseer" if dataset == "cite" else dataset
        with ZipFile(download(spec, offline=True)) as z:
            for kind in ("adj", "feat", "label"):
                with (
                    z.open(f"{prefix}_{kind}.npy") as src,
                    (dest / f"{dataset}_{kind}.npy").open("wb") as out,
                ):
                    shutil.copyfileobj(src, out)
        env = dict(
            os.environ,
            OMP_NUM_THREADS="2",
            VECLIB_MAXIMUM_THREADS="2",
            TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        )
        # The authors' CLI converts a string to bool. An empty argument selects CPU.
        proc = subprocess.run(
            [
                sys.executable,
                "-Bu",
                str(repo / "main.py"),
                "--cuda",
                "",
                "--name",
                dataset,
                "--seed",
                str(seed),
                "--show_training_details",
                "True",
            ],
            env=env,
            cwd=work,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
    scores = re.findall(
        r":acc ([\d.-]+) , nmi ([\d.-]+) , ari ([\d.-]+) , f1 ([\d.-]+)", proc.stdout
    )
    best = re.search(
        r"ACC: ([\d.-]+), NMI: ([\d.-]+), ARI: ([\d.-]+), F1: ([\d.-]+)", proc.stdout
    )
    if len(scores) != 401 or best is None:
        raise ValueError("Incomplete upstream output")
    rows = [
        dict(epoch=i, **dict(zip(METRICS, map(float, s), strict=True)))
        for i, s in enumerate(scores)
    ]
    receipt = dict(
        dataset=dataset,
        seed=seed,
        git=PIN,
        archive=spec.sha256,
        checkpoint=hashlib.sha256(weight.read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        device="cpu",
        best=dict(zip(METRICS, map(float, best.groups()), strict=True)),
        last=rows[-1],
        initial=rows[0],
    )
    if receipt["best"]["acc"] != max(r["acc"] for r in rows[1:]):
        raise ValueError("Unexpected author selection rule")
    for ext, text in [
        ("csv", csv_text(rows)),
        ("json", json.dumps(receipt, indent=2) + "\n"),
    ]:
        with atomic_output(output / f"{dataset}-{seed}.{ext}") as path:
            path.write_text(text)
    print(dataset, seed, receipt["best"], receipt["last"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED, default=SUPPORTED)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "runs/published_implementation"
    )
    args = parser.parse_args()
    for name in args.datasets:
        reference(args.checkout, name, args.seed, args.output)
