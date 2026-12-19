"""Audit and summarize the full comparison. A final freeze requires every endpoint."""

import argparse
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from baselines.train import READOUTS, plan
from scripts.table3_run import DATASETS, OUTPUT, complete, digest, fingerprint
from src.data import DATASETS as registry, load_dataset
from src.data.download import atomic_output, PROJECT
from src.evaluate import aggregate_results, relative_error
from src.metrics import METRICS, evaluate_clustering
from src.stopping import csv_text

ORIGINAL = PROJECT / "results/table3/original"
REFS = PROJECT / "configs/table3.csv"
METHODS = ("K-Means", "DFCN", "DCRN-A", *READOUTS)


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def original():
    """Verify the preserved 180 endpoints and table hashes before accepting any data."""
    manifest = json.loads((ORIGINAL / "manifest.json").read_text())
    for file, sha in manifest["tables"].items():
        if digest(ORIGINAL / file) != sha:
            raise ValueError(f"Changed original {file}")
    data = {}
    for f in ("endpoints", "attributes"):
        for r in read(ORIGINAL / f"{f}.csv"):
            ds, m, s = r["dataset"], r["model"], int(r["seed"])
            if (
                r["dataset_sha256"] != registry[ds].sha256
                or r["source"] != manifest["src_sha256"]
            ):
                raise ValueError("Changed graph or source")
            data[ds, m, s] = dict(
                dataset=ds,
                model=m,
                seed=s,
                source=r["source"],
                runtime=r.get("torch_version", "CPU K-Means"),
                wandb_id=r.get("wandb_id", ""),
                **{k: float(r[k]) for k in METRICS},
            )
    if set(data) != {
        (d, m, s) for d in DATASETS for m in METHODS[:3] for s in range(10)
    }:
        raise ValueError("Missing initial results")
    return data


def audit(root):
    """Check formal records and recompute all four metrics from stored assignments."""
    data = original()
    files = {
        str(p.relative_to(PROJECT)): digest(p)
        for p in (ORIGINAL / "manifest.json", REFS)
    }
    source = fingerprint()
    for (ds, m, seed), row in data.items():
        link = root / "formal" / ds / str(seed) / f"{m}.wandb-id"
        if m == "K-Means" and link.exists():
            row["wandb_id"] = link.read_text().strip()
    for ds in DATASETS:
        labels = None
        for path in sorted((root / "formal" / ds).glob("*/*.json")):
            record = json.loads(path.read_text())
            meta = record["meta"]
            m, s = record["model"], meta["seed"]
            training = "SDCN" if m == "SDCN-Q" else m
            archive = path.with_suffix(".npz")
            if (
                m not in READOUTS
                or type(s) is not int
                or s not in range(10)
                or meta["dataset"] != ds
                or path != root / "formal" / ds / str(s) / f"{m}.json"
                or meta["training_method"] != training
                or meta["source"] != source
                or meta["config"] != plan(training, ds, False)
                or meta["dataset_sha256"] != registry[ds].sha256
                or not complete(record)
                or digest(archive) != record["arrays_sha256"]
            ):
                raise ValueError(f"Invalid endpoint: {path}")
            if labels is None:
                labels = load_dataset(ds, offline=True).labels
            with np.load(archive, allow_pickle=False) as arrays:
                z = arrays["embedding"]
                if z.ndim != 2 or len(z) != len(labels) or not np.isfinite(z).all():
                    raise ValueError(archive)
                scores = evaluate_clustering(labels, arrays["assignments"])
            if any(
                not math.isclose(scores[k], record["scores"][k], abs_tol=1e-8)
                for k in METRICS
            ):
                raise ValueError(f"Score mismatch: {path}")
            for item in (path, archive):
                files[str(item.relative_to(root))] = digest(item)
            runtime = "/".join(
                str(meta[k])
                for k in ("device", "gpu", "torch", "numpy", "sklearn", "python")
            )
            link = path.with_suffix(".wandb-id")
            data[ds, m, s] = dict(
                dataset=ds,
                model=m,
                seed=s,
                source=source,
                runtime=runtime,
                wandb_id=link.read_text().strip() if link.exists() else "",
                **scores,
            )
    return data, files


def summary(data):
    """Produce one row per metric, leaving comparisons blank until all ten seeds exist."""
    refs = {
        (r["dataset"], r["model"], r["metric"]): float(r["mean_pct"])
        for r in read(REFS)
    }
    rows = []
    for ds in DATASETS:
        for m in METHODS:
            group = [data[ds, m, s] for s in range(10) if (ds, m, s) in data]
            if len({r["runtime"] for r in group}) > 1:
                raise ValueError(f"Mixed runtime: {ds}/{m}")
            stats = aggregate_results(group) if group else {}
            for metric in METRICS:
                ref = refs[ds, m, metric]
                avg = 100 * stats[metric]["mean"] if group else None
                sd = 100 * stats[metric]["std"] if len(group) > 1 else None
                done = len(group) == 10
                rows.append(
                    dict(
                        dataset=ds,
                        model=m,
                        metric=metric,
                        n=len(group),
                        status="complete"
                        if done
                        else "partial"
                        if group
                        else "pending",
                        mean_pct=avg,
                        std_pct=sd,
                        paper_pct=ref,
                        gap_pp=avg - ref if done else None,
                        relative_error_pct=relative_error(avg, ref) if done else None,
                    )
                )
    return rows


def export(root, out, freeze=False):
    """Write progress or atomically publish a new complete snapshot. Never replace a freeze."""
    data, files = audit(root)
    rows = summary(data)
    out = out / ("frozen" if freeze else "progress")
    if freeze and (
        len(data) != 840 or len(rows) != 336 or any(r["n"] != 10 for r in rows)
    ):
        raise ValueError(f"Incomplete: {len(data)}/840. Freeze refused.")
    if out.name == "frozen" and out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for name, records in [("main", rows), ("endpoints", list(data.values()))]:
            f = stage / f"{name}.csv"
            f.write_text(csv_text(records))
            files[f.name] = digest(f)
        if freeze:
            for key in files.copy():
                if key.startswith("formal/"):
                    target = stage / key
                    target.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(root / key, target)
                    if digest(target) != files[key]:
                        raise ValueError(target)
            for f in [
                REFS,
                *ORIGINAL.glob("*"),
                *(PROJECT / "baselines").glob("*.py"),
                PROJECT / "scripts/table3_run.py",
                PROJECT / "scripts/table3_report.py",
                *(PROJECT / "src").rglob("*.py"),
                PROJECT / "configs/datasets.json",
            ]:
                target = stage / f.relative_to(PROJECT)
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(f, target)
                files[str(target.relative_to(stage))] = digest(target)
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    complete=freeze, count=len(data), source=fingerprint(), files=files
                ),
                indent=2,
            )
            + "\n"
        )
        if freeze:
            stage.rename(out)
        else:
            for f in stage.iterdir():
                with atomic_output(out / f.name) as target:
                    shutil.copyfile(f, target)
    print(
        f"{len(data)}/840 results, {sum(r['n'] == 10 for r in rows)}/336 comparisons at {out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=Path("runs/table3/reports"))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    export(args.root, args.out, args.freeze)
