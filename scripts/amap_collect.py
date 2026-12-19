"""Audit and archive a downloaded AMAP pilot or full Colab export."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.amap_gap import (
    ARMS,
    DEFAULT,
    WEIGHT_SHA,
    DCRNConfig,
    provenance,
    record,
    sha,
    summarize,
    write_csv,
)
from src.data import load_dataset
from src.metrics import METRICS, evaluate_clustering


def check(condition, where):
    if not condition:
        raise ValueError(f"AMAP verification failed at {where}")


def check_csv(path, rows):
    with path.open(newline="") as f:
        for i, (actual, expected) in enumerate(
            zip(csv.DictReader(f), rows, strict=True), 2
        ):
            check(actual.keys() == expected.keys(), path)
            for key, value in expected.items():
                cell = actual[key]
                ok = (
                    math.isclose(float(cell), value, rel_tol=0, abs_tol=1e-8)
                    if isinstance(value, float)
                    else cell == ("" if value is None else str(value))
                )
                check(ok, (path, i, key))


def audit_run(path, g, seed, arm, features, checkpoints):
    pca, row, balance, upstream, ref = ARMS[arm]
    result = json.loads(path.read_text())
    meta = result["meta"]
    cfg = DCRNConfig(lr=1e-3, epochs=400)
    # Only the exported hashes are available for the independently trained weights.
    ck = (
        WEIGHT_SHA
        if upstream
        else checkpoints.setdefault((pca, row), meta["checkpoint"])
    )
    check(len(bytes.fromhex(ck)) == 32 and (ck == WEIGHT_SHA) == upstream, path)
    digest = features.setdefault(pca, meta["features"])
    check(
        len(bytes.fromhex(digest)) == 32 and (not pca or digest != features[False]),
        path,
    )
    check(
        meta
        == dict(
            seed=seed,
            arm=arm,
            reference=ref,
            pca100=pca,
            pretraining_normalization="row" if row else "symmetric",
            balance=balance,
            upstream=upstream,
            checkpoint=ck,
            config=asdict(cfg),
            features=digest,
        ),
        path,
    )
    scale = result["scale"]
    check(math.isfinite(scale) and scale > 0 and (balance or scale == 1), path)
    losses = {key: np.asarray(series) for key, series in result["losses"].items()}
    check(
        all(x.shape == (cfg.epochs,) and np.isfinite(x).all() for x in losses.values()),
        path,
    )
    total = (
        losses["reconstruction"]
        + cfg.kl_weight * losses["kl"]
        + losses["sample"]
        + losses["feature"]
        + cfg.gamma * losses["propagation"]
    )
    check(np.allclose(total, losses["total"], rtol=1e-6, atol=1e-7), path)
    archive = path.with_suffix(".npz")
    check(sha(archive) == result["arrays_sha256"], archive)
    shares = {}
    with np.load(archive, allow_pickle=False) as arrays:
        n = len(g.labels)
        for stage in ("joint", "final"):
            z, ids = arrays[stage], arrays[stage + "_ids"]
            check(z.shape == (n, 20) and np.isfinite(z).all(), archive)
            check(
                ids.shape == (n,)
                and ids.dtype.kind in "iu"
                and ids.min() >= 0
                and ids.max() < g.spec.classes,
                archive,
            )
            scores = evaluate_clustering(g.labels, ids)
            check(
                all(
                    abs(scores[k] - result["scores"][stage][k]) < 1e-8 for k in METRICS
                ),
                archive,
            )
            result["scores"][stage] = scores
            shares[stage] = 100 * np.bincount(ids).max() / n
    return result, shares


def collect(folder, mode):
    seeds = range({"pilot": 3, "full": 10}[mode])
    g = load_dataset("amap", offline=True)
    env = json.loads((folder / "environment.json").read_text())
    local = provenance("cpu", g, False)
    for key in ("source", "data", "smoke", "author_sha256"):
        check(env[key] == local[key], key)
    check(env["device"] == "cuda" and env["gpu"], "device")
    raw = hashlib.sha256(g.features.toarray().tobytes()).hexdigest()
    files = [
        Path(name)
        for name in ("environment.json", "scores.csv", "summary.csv")
    ]
    records, rows, paired = {}, [], []
    for seed in seeds:
        checkpoints, features = {}, {False: raw}
        for arm, (*_, ref) in ARMS.items():
            path = Path(str(seed), arm + ".json")
            files.extend([path, path.with_suffix(".npz")])
            r, shares = audit_run(folder / path, g, seed, arm, features, checkpoints)
            records[seed, arm] = r
            for stage in ("joint", "final"):
                scores = r["scores"][stage]
                rows.append(
                    dict(seed=seed, arm=arm, stage=stage, scale=r["scale"], **scores)
                )
                if ref:
                    baseline = records[seed, ref]["scores"][stage]
                    paired.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            reference=ref,
                            stage=stage,
                            **{
                                k + "_pp": 100 * (scores[k] - baseline[k])
                                for k in METRICS
                            },
                        )
                    )
                rows[-1]["largest_cluster_pct"] = shares[stage]
    summary = summarize(records)
    check_csv(
        folder / "scores.csv",
        [{k: v for k, v in r.items() if k != "largest_cluster_pct"} for r in rows],
    )
    check_csv(folder / "summary.csv", summary)
    archive = DEFAULT / "verified" / mode
    out = DEFAULT / "summaries" / mode
    hashes = {str(p): sha(folder / p) for p in files}
    if (out / "manifest.json").exists():
        check(json.loads((out / "manifest.json").read_text())["files"] == hashes, out)
    for p in files:
        dest = archive / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(folder / p, dest)
        check(sha(dest) == hashes[str(p)], dest)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "paired.csv", paired)
    write_csv(out / "summary.csv", summary)
    if mode == "full":
        write_csv(
            out / "followup.csv",
            summarize({k: v for k, v in records.items() if k[0] >= 3}),
        )
    record(
        out / "manifest.json", dict(environment=env, runs=len(records), files=hashes)
    )
    print(
        f"Verified {len(records)} runs, {len(rows)} partitions, {len(summary)} summary rows. Saved to {out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    collect(args.folder, args.mode)
