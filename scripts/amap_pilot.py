"""Train the CPU PCA-100 controls for seeds 0–2 and audit the paired AMAP comparisons."""

import csv
from pathlib import Path
from dataclasses import replace, asdict
from statistics import mean, pstdev

import torch
from threadpoolctl import threadpool_limits

from scripts.amap_gap import (
    BASE,
    DEFAULT,
    WEIGHT_SHA,
    features,
    score,
    sha,
    write_csv,
    record,
    provenance,
)
from src.data import load_dataset
from src.data.download import atomic_output
from src.metrics import METRICS
from src.train import graph_tensors, load_pretrained, revised_dblp, train_dfcn


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def comparison(name, pairs):
    rows = []
    for metric in METRICS:
        a, b = zip(
            *[
                (100 * float(left[metric]), 100 * float(right[metric]))
                for left, right in pairs
            ]
        )
        diffs = [y - x for x, y in zip(a, b, strict=True)]
        rows.append(
            dict(
                test=name,
                metric=metric,
                n=len(a),
                control_pct=mean(a),
                control_sd=pstdev(a),
                changed_pct=mean(b),
                changed_sd=pstdev(b),
                delta_pp=mean(diffs),
                delta_sd=pstdev(diffs),
                wins=sum(v > 0 for v in diffs),
                ties=diffs.count(0),
            )
        )
    return rows


def summarize(probes, pilot):
    rows = probes + pilot
    index = {(r["weights"], r["features"], r["graph"], int(r["seed"])): r for r in rows}
    if len(index) != 66 or len(rows) != 66:
        raise ValueError("Expected 60 fixed readouts and six independent PCA controls")
    if any(r["checkpoint"] != WEIGHT_SHA for r in probes if r["weights"] == "author"):
        raise ValueError("Unexpected author checkpoint")
    tests = [
        (
            "K-means dense raw to PCA",
            ("none", "raw", "none"),
            ("none", "pca100", "none"),
            10,
        ),
        (
            "Own raw fixed weights, symmetric to row",
            ("own", "raw", "symmetric"),
            ("own", "raw", "row"),
            10,
        ),
        (
            "Author PCA fixed weights, symmetric to row",
            ("author", "pca100", "symmetric"),
            ("author", "pca100", "row"),
            10,
        ),
        (
            "Own PCA retrained, symmetric to row",
            ("own", "pca100", "symmetric"),
            ("own", "pca100", "row"),
            3,
        ),
        (
            "PCA row, own to author weights",
            ("own", "pca100", "row"),
            ("author", "pca100", "row"),
            3,
        ),
        (
            "PCA symmetric, own to author weights",
            ("own", "pca100", "symmetric"),
            ("author", "pca100", "symmetric"),
            3,
        ),
    ]
    summary = []
    for name, a, b, n in tests:
        pairs = [(index[(*a, s)], index[(*b, s)]) for s in range(n)]
        if "fixed weights" in name and any(
            x["checkpoint"] != y["checkpoint"] for x, y in pairs
        ):
            raise ValueError("Unpaired weights")
        summary.extend(comparison(name, pairs))
    return summary


def run():
    root = DEFAULT / "cpu"
    dest = BASE / "analysis"
    g = load_dataset("amap", offline=True)
    cfg, kwargs = revised_dblp(len(g.labels))
    rows = []
    for seed in range(3):
        x = features(g.features.toarray(), seed)
        for mode in ("row", "symmetric"):
            path = root / f"pca-{mode}-{seed}.pt"
            cfg = replace(cfg, normalization=mode, finetune_epochs=0)
            if not path.exists():
                with atomic_output(path) as tmp:
                    train_dfcn(
                        x,
                        g.adjacency,
                        g.spec.classes,
                        config=cfg,
                        seed=seed,
                        model_kwargs=kwargs,
                        pretrained_path=tmp,
                    )
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (
                state["seed"] != seed
                or state["config"] != asdict(cfg)
                or len(state["history"]["joint"]) != 100
            ):
                raise ValueError(path)
            xt, a = graph_tensors(x, g.adjacency, normalization=mode)
            with torch.no_grad():
                model = load_pretrained(path)
                _, scores = score(model.encode(xt, a).z.numpy(), g, seed)
            rows.append(
                dict(
                    seed=seed,
                    weights="own",
                    features="pca100",
                    graph=mode,
                    scale=1.0,
                    checkpoint=sha(path),
                    **scores,
                )
            )
            print(seed, mode, scores, flush=True)
    probes = dest / "amap_probes.csv"
    summary = summarize(read(probes), rows)
    write_csv(dest / "amap_pilot.csv", rows)
    write_csv(dest / "amap_contrasts.csv", summary)
    record(
        dest / "amap_pilot.json",
        dict(
            **provenance("cpu", g, False),
            pilot_script=sha(Path(__file__)),
            probes=sha(probes),
            pilot=sha(dest / "amap_pilot.csv"),
            summary=sha(dest / "amap_contrasts.csv"),
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        run()
