"""Arrange the recomputed metrics in the order used by the DCRN report."""


def report_views(tables, edge_counts):
    def index(name, metric="acc"):
        return {
            (r["dataset"], r["model"]): r for r in tables[name] if r["metric"] == metric
        }

    def score(row, spread=True):
        value = f"{row['mean_pct']:.2f}"
        return value + f" ± {row['sd_pct']:.2f}" if spread else value

    def pivot(name, *, transpose=False, spread=True):
        groups = {}
        for (ds, model), row in index(name).items():
            key, field = (model, ds) if transpose else (ds, model)
            label = "model" if transpose else "dataset"
            groups.setdefault(key, {label: key})[field] = score(row, spread)
        return list(groups.values())

    def effects(row):
        return dict(
            delta_pp=f"{row['delta_pp']:+.2f}", wins=f"{row['wins']}/{row['n']}"
        )

    yield (
        "accuracy_vs_paper",
        [
            dict(
                dataset=ds,
                paper_acc=f"{r['paper_pct']:.2f}",
                acc=score(r, False),
                gap_pp=f"{r['gap_pp']:+.2f}",
                relative_error_pct=f"{r['relative_error_pct']:.2f}",
            )
            for (ds, model), r in index("main").items()
            if model == "DCRN-A"
        ],
    )
    fixed = []
    for r in tables["fixed"]:
        if r["model"] == "matched":
            control = index("fixed", r["metric"])["amap", "original"]
            fixed.append(
                dict(
                    metric=r["metric"],
                    original=score(control, False),
                    matched=score(r, False),
                    **effects(r),
                )
            )
    yield "fixed_checkpoint_balance", fixed
    joint = index("joint")
    yield (
        "amap_before_and_after",
        [
            dict(
                arm=arm,
                joint_acc=score(joint[ds, arm], False),
                final_acc=score(r),
                reference=r.get("reference", ""),
                **(effects(r) if "reference" in r else {}),
            )
            for (ds, arm), r in index("final").items()
        ],
    )
    measurements = {(r["dataset"], r["model"]): {} for r in tables["propagation"]}
    for r in tables["propagation"]:
        measurements[r["dataset"], r["model"]][r["metric"]] = score(r)
    yield (
        "propagation_ablation",
        [
            dict(
                dataset=ds,
                model=model,
                paper_acc=f"{r['paper_pct']:.2f}",
                **measurements[ds, model],
                gap_pp=f"{r['gap_pp']:+.2f}",
            )
            for (ds, model), r in index("propagation").items()
        ],
    )
    views = index("view")
    yield (
        "view_specific_propagation",
        [
            dict(row, **effects(views[row["dataset"], "DCRN-A-V"]))
            for row in pivot("view", spread=False)
        ],
    )
    yield "epoch_selection", pivot("selection", spread=False)
    yield "correlation_ablation", pivot("correlation_ten")
    # Table XII uses the label Baseline-F-S for the dual loss.
    correlation = {}
    for r in tables["correlation_ten"]:
        model = r["model"]
        row = correlation.setdefault(
            (r["dataset"], model),
            dict(
                dataset=r["dataset"],
                model="Baseline-F-S" if model == "Baseline-D" else model,
                n=r["n"],
            ),
        )
        row[r["metric"]] = score(r)
    yield "table_XII", list(correlation.values())
    edges = index("edges")
    yield (
        "matched_edge_removal",
        [
            dict(
                dataset=ds,
                undirected_edges=count,
                **{
                    model: score(edges[ds, model])
                    for model in ("Edge-10", "Random-E10")
                },
                **effects(edges[ds, "Edge-10"]),
            )
            for ds, count in edge_counts.items()
        ],
    )
    yield "accuracy_by_method", pivot("full", transpose=True)
