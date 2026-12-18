"""Describe discrepancies from a verified, frozen study without selecting favorable seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

from scripts.table3_report import ORIGINAL, METHODS, DATASETS, read
from scripts.table3_run import digest
from src.data.download import atomic_output
from src.metrics import METRICS
from src.stopping import csv_text


def paired(a, b):
    """Compare scores on the same seeds in percentage points, including losses and ties."""
    delta = [100 * (x - y) for x, y in zip(a, b, strict=True)]
    return dict(
        n=len(delta),
        mean_pp=mean(delta),
        std_pp=pstdev(delta),
        wins=sum(v > 0 for v in delta),
        ties=delta.count(0),
        pilot_pp=mean(delta[:3]),
        follow_up_pp=mean(delta[3:]),
    )


def gap_tables(snapshot):
    """Verify a snapshot before ranking absolute gaps and comparing each method to DCRN-A."""
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if not manifest.get("complete") or manifest["count"] != 840:
        raise ValueError("Require a final frozen snapshot")
    for file, sha in manifest["files"].items():
        if digest(snapshot / file) != sha:
            raise ValueError(f"Artifact changed: {file}")
    values = {
        (r["dataset"], r["model"], int(r["seed"])): r
        for r in read(snapshot / "endpoints.csv")
    }
    if len(values) != 840:
        raise ValueError("Missing results")
    main = read(snapshot / "main.csv")
    pairs = []
    wide = []
    for ds in DATASETS:
        for m in METHODS:
            row = dict(dataset=ds, model=m)
            for k in METRICS:
                base = [float(values[ds, "DCRN-A", s][k]) for s in range(10)]
                scores = [float(values[ds, m, s][k]) for s in range(10)]
                if m != "DCRN-A":
                    pairs.append(
                        dict(
                            dataset=ds,
                            metric=k,
                            model="DCRN-A",
                            reference=m,
                            **paired(base, scores),
                        )
                    )
                row[k] = f"{100 * mean(scores):.2f} ± {100 * pstdev(scores):.2f}"
            wide.append(row)
    return {
        "Table-3": wide,
        "contrasts": pairs,
        "ranked_gaps": sorted(main, key=lambda r: -abs(float(r["gap_pp"]))),
    }


def diagnostics():
    """Validate matched joint checkpoints and contrast representations with formal endpoints."""
    d = ORIGINAL.parent
    control = read(d / "amap_balance.csv")
    raw = read(ORIGINAL / "endpoints.csv")
    scores = {(r["dataset"], r["model"], int(r["seed"])): r for r in raw}
    stage_rows = []
    for ds in DATASETS:
        outcomes = read(d / "diagnostics" / f"{ds}.csv")
        trace = {(r["stage"], int(r["seed"])): r for r in outcomes}
        for seed in range(10):
            sha = scores[ds, "DCRN-A", seed]["checkpoint_sha256"]
            if scores[ds, "DFCN", seed]["checkpoint_sha256"] != sha:
                raise ValueError(ds)
            if any(
                r["checkpoint_sha256"] != sha
                for (_, s), r in trace.items()
                if s == seed
            ):
                raise ValueError(ds)
        for metric in METRICS:

            def values(stage):
                return [float(trace[stage, s][metric]) for s in range(10)]

            for stage in ["ae", "igae", "mixed", "local", "fused", "DFCN", "DCRN-A"]:
                a = (
                    values(stage)
                    if stage not in ("DCRN-A", "DFCN")
                    else [float(scores[ds, stage, s][metric]) for s in range(10)]
                )
                stage_rows.append(
                    dict(
                        dataset=ds,
                        metric=metric,
                        stage=stage,
                        mean_pct=100 * mean(a),
                        std_pct=100 * pstdev(a),
                        **paired(a, values("fused")),
                    )
                )
        if ds == "amap":
            for r in control:
                trace_row = trace[
                    "fused" if r["stage"] == "full" else r["stage"], int(r["seed"])
                ]
                if r["checkpoint_sha256"] != trace_row["checkpoint_sha256"]:
                    raise ValueError("Unpaired AMAP result")
                if r["condition"] == "original" and any(
                    abs(float(r[m]) - float(trace_row[m])) > 1e-7 for m in METRICS
                ):
                    raise ValueError("Control changed")
    changes = []
    for stage in ("mixed", "full"):
        for metric in METRICS:
            a, b = [
                [
                    float(r[metric])
                    for r in sorted(control, key=lambda r: int(r["seed"]))
                    if r["condition"] == condition and r["stage"] == stage
                ]
                for condition in ("matched", "original")
            ]
            if len(a) != 10:
                raise ValueError("Incomplete AMAP diagnostics")
            changes.append(
                dict(
                    stage=stage,
                    metric=metric,
                    matched_pct=100 * mean(a),
                    original_pct=100 * mean(b),
                    **paired(a, b),
                )
            )
    author = []
    for file in sorted((d / "author").glob("*.json")):
        r = json.loads(file.read_text())
        ds, s = r["dataset"], r["seed"]
        for metric in METRICS:
            own = float(scores[ds, "DCRN-A", s][metric])
            last, best = r["last"][metric], r["best"][metric]
            author.append(
                dict(
                    dataset=ds,
                    seed=s,
                    metric=metric,
                    independent_pct=100 * own,
                    author_last_pct=100 * last,
                    author_selected_pct=100 * best,
                    selection_change_pp=100 * (best - last),
                    last_minus_own_pp=100 * (last - own),
                )
            )
    return {
        "stages_vs_joint": stage_rows,
        "scale_changes": changes,
        "author_comparison": author,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, default=ORIGINAL.parent / "analysis")
    args = parser.parse_args()
    tables = diagnostics()
    if args.snapshot:
        tables.update(gap_tables(args.snapshot))
    for name, rows in tables.items():
        if rows:
            with atomic_output(args.output / f"{name}.csv") as path:
                path.write_text(csv_text(rows))
            print(name, len(rows))
