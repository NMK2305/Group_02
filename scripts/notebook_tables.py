"""Rebuild report tables from per-seed measurements using Python's standard library."""

import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean, pstdev

METRICS = ("acc", "nmi", "ari", "macro_f1")


def summarize(rows, datasets, models, seeds, metrics=METRICS, references=None):
    """Require a complete rectangular study. Scores enter as fractions."""
    runs = defaultdict(dict)
    for row in rows:
        dataset, model, seed = row["dataset"], row["model"], int(row["seed"])
        group = runs[dataset, model]
        if (
            dataset not in datasets
            or model not in models
            or seed not in seeds
            or seed in group
        ):
            raise ValueError(
                f"Unexpected or duplicate result: {dataset}/{model}/{seed}"
            )
        group[seed] = {}
        for metric in metrics:
            value = float(row[metric])
            if not (-1 if metric == "ari" else 0) <= value <= 1:
                raise ValueError(f"Invalid {metric} for {dataset}/{model}/{seed}")
            group[seed][metric] = 100 * value

    for dataset in datasets:
        for model in models:
            missing = set(seeds) - runs[dataset, model].keys()
            if missing:
                raise ValueError(f"Missing {dataset}/{model} seeds: {sorted(missing)}")

    results = []
    for dataset in datasets:
        for model in models:
            ref = (references or {}).get(model)
            for metric in metrics:
                scores = [runs[dataset, model][s][metric] for s in seeds]
                row = dict(
                    dataset=dataset,
                    model=model,
                    metric=metric,
                    n=len(seeds),
                    mean_pct=mean(scores),
                    sd_pct=pstdev(scores),
                )
                if ref:
                    delta = [
                        runs[dataset, model][s][metric] - runs[dataset, ref][s][metric]
                        for s in seeds
                    ]
                    row.update(
                        reference=ref,
                        delta_pp=mean(delta),
                        wins=sum(x > 0 for x in delta),
                    )
                results.append(row)
    return results


def formatted(summary):
    """Display one row per method, keeping the numeric export at full precision."""
    groups = {}
    for row in summary:
        key = row["dataset"], row["model"]
        group = groups.setdefault(key, dict(dataset=key[0], model=key[1], n=row["n"]))
        group[row["metric"]] = f"{row['mean_pct']:.2f} ± {row['sd_pct']:.2f}"
        if row["metric"] == "acc" and "reference" in row:
            group.update(
                reference=row["reference"],
                delta_pp=f"{row['delta_pp']:+.2f}",
                wins=f"{row['wins']}/{row['n']}",
            )
    return list(groups.values())


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def show_table(name, rows):
    """Render full HTML tables even when the notebook environment truncates data frames."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    print(name)
    try:
        from IPython.display import HTML, display
    except ImportError:
        print(" | ".join(fields))
        for row in rows:
            print(" | ".join(str(row.get(k, "")) for k in fields))
        return
    headings = "".join(f"<th>{escape(k)}</th>" for k in fields)
    cells = "".join(
        "<tr>"
        + "".join(f"<td>{escape(str(row.get(k, '')))}</td>" for k in fields)
        + "</tr>"
        for row in rows
    )
    display(
        HTML(f"<table><thead><tr>{headings}</tr></thead><tbody>{cells}</tbody></table>")
    )


def rebuild(studies, output, show=True):
    """Write numeric and display CSVs, plus paper comparisons where available."""
    tables = {}
    for name, study_data in studies.items():
        settings = dict(study_data)
        paper = settings.pop("paper", None)
        summary = summarize(**settings)
        if paper:
            for r in summary:
                ref = paper[r["dataset"]][r["model"]][r["metric"]]
                if not math.isfinite(ref) or ref == 0:
                    raise ValueError("Invalid paper reference")
                gap = r["mean_pct"] - ref
                r.update(
                    paper_pct=ref, gap_pp=gap, relative_error_pct=100 * abs(gap / ref)
                )
        tables[name] = summary
    output = Path(output)
    for name, summary in tables.items():
        display_rows = formatted(summary)
        write_rows(output / f"{name}.csv", display_rows)
        write_rows(output / f"{name}-metrics.csv", summary)
        if show:
            show_table(name, display_rows)
            if "paper_pct" in summary[0]:
                show_table(
                    name + " compared with the paper",
                    [
                        {
                            k: round(v, 3) if isinstance(v, float) else v
                            for k, v in r.items()
                            if k
                            in (
                                "dataset",
                                "model",
                                "metric",
                                "mean_pct",
                                "paper_pct",
                                "gap_pp",
                                "relative_error_pct",
                            )
                        }
                        for r in summary
                    ],
                )
    return tables
