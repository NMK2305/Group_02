"""Numerical checks for statements accompanying the experimental tables."""

from collections import Counter
from statistics import mean


def paired_scores(study, dataset, model, reference, metric="acc"):
    """Subtract within seeds before averaging. Ties count for neither method."""
    scores = {
        (r["model"], int(r["seed"])): float(r[metric])
        for r in study["rows"]
        if r["dataset"] == dataset
    }
    delta = [100 * (scores[model, s] - scores[reference, s]) for s in study["seeds"]]
    return dict(
        dataset=dataset,
        model=model,
        reference=reference,
        metric=metric,
        n=len(delta),
        delta_pp=mean(delta),
        wins=sum(d > 0 for d in delta),
        ties=delta.count(0),
    )


def compare_core(study, summary, author_curve):
    """Keep the published reference separate from the single CPU replication."""
    scores = [r for r in summary if r["model"] == "DCRN-A"]
    gaps = []
    for metric in ["acc", "all four metrics"]:
        group = [r for r in scores if metric != "acc" or r["metric"] == "acc"]
        gaps.append(
            dict(
                metric=metric,
                comparisons=len(group),
                below_paper=sum(r["gap_pp"] < 0 for r in group),
                mean_relative_error_pct=mean(r["relative_error_pct"] for r in group),
            )
        )
    yield "mean_relative_errors", gaps
    yield (
        "paired_core_accuracy",
        [
            paired_scores(study, d, "DCRN-A", m)
            for d in study["datasets"]
            for m in ("DFCN", "K-Means")
        ],
    )
    final = 100 * float(
        next(
            r["acc"]
            for r in study["rows"]
            if r["dataset"] == "dblp" and r["model"] == "DCRN-A" and int(r["seed"]) == 3
        )
    )
    last, best = 100 * author_curve[-1], 100 * max(author_curve[1:])
    yield (
        "dblp_epoch_selection",
        [
            dict(
                dataset="dblp",
                seed=3,
                implementation_acc=final,
                published_code_final=last,
                published_code_peak=best,
                selection_gain_pp=best - last,
                final_gap_pp=final - last,
            )
        ],
    )


def rank_methods(study, summary):
    """Rank unrounded means for each dataset and metric, including ties."""
    winners = Counter()
    ranks = []
    for ds in study["datasets"]:
        for metric in study["metrics"]:
            scores = {
                r["model"]: r["mean_pct"]
                for r in summary
                if r["dataset"] == ds and r["metric"] == metric
            }
            top = max(scores.values())
            for method, score in scores.items():
                rank = 1 + sum(value > score for value in scores.values())
                if rank == 1:
                    winners[method] += 1
                ranks.append(
                    dict(
                        dataset=ds,
                        metric=metric,
                        method=method,
                        rank=rank,
                        score_pct=score,
                        gap_to_leader_pp=score - top,
                    )
                )
    yield "method_rankings", ranks
    yield (
        "metric_wins",
        [dict(method=m, first_places=n) for m, n in winners.most_common()],
    )
    yield (
        "paired_accuracy_against_mvgrl",
        [paired_scores(study, d, "DCRN-A", "MVGRL") for d in study["datasets"]],
    )


def compare_amap(studies, shares):
    """Separate the exploratory seeds from the seven follow-up seeds."""
    contrasts = []
    for name, seeds in [
        ("pilot", range(3)),
        ("follow_up", range(3, 10)),
        ("all", range(10)),
    ]:
        for stage in ("joint", "final"):
            study = dict(studies[stage], seeds=list(seeds))
            for model, reference in [
                *study["references"].items(),
                ("pca_row_normalization", "control"),
            ]:
                contrasts.append(
                    dict(
                        subset=name,
                        stage=stage,
                        **paired_scores(study, "amap", model, reference),
                    )
                )
    yield "amap_seed_subsets", contrasts
    before, after = (
        {
            (r["model"], int(r["seed"])): 100 * float(r["acc"])
            for r in studies[stage]["rows"]
        }
        for stage in ("joint", "final")
    )
    changes = []
    for arm in studies["final"]["models"]:
        keys = [(arm, s) for s in studies["final"]["seeds"]]
        delta = [after[k] - before[k] for k in keys]
        changes.append(
            dict(
                treatment=arm,
                change_pp=mean(delta),
                decreases=sum(v < 0 for v in delta),
                largest_cluster_before_pct=mean(shares[arm]["joint"]),
                largest_cluster_final_pct=mean(shares[arm]["final"]),
            )
        )
    yield "amap_stage_changes", changes


def compare_components(studies):
    """Within each ablation, vary one component at a time on identical seeds."""
    pairs = [
        ("edges", "Edge-10", "Random-E10"),
        ("edges", "Edge-10", "DCRN-A"),
        ("edges", "Random-E10", "DCRN-A"),
        ("wiki_shared", "DCRN-A", "DFCN"),
        ("propagation", "Baseline-D", "DFCN"),
        ("propagation", "Baseline-P", "DFCN"),
        ("propagation", "DCRN-A", "Baseline-D"),
        ("correlation", "Baseline-S", "DFCN"),
        ("correlation", "Baseline-D", "Baseline-S"),
        ("correlation", "Baseline-D", "Baseline-F"),
    ]
    pairs += [
        ("correlation_ten", model, ref)
        for name, model, ref in pairs
        if name == "correlation"
    ]
    return [
        dict(study=name, **paired_scores(studies[name], ds, model, ref))
        for name, model, ref in pairs
        if name in studies
        for ds in studies[name]["datasets"]
    ]


def wiki_tests(study):
    """Compute two-sided paired tests using the original, unrounded seed scores."""
    from scipy.stats import ttest_rel, wilcoxon

    values = {(r["model"], int(r["seed"])): float(r["acc"]) for r in study["rows"]}
    a, b = ([values[m, s] for s in study["seeds"]] for m in ("DCRN-A", "DFCN"))
    return [
        dict(
            **paired_scores(study, "wiki", "DCRN-A", "DFCN"),
            paired_t_p=float(ttest_rel(a, b).pvalue),
            wilcoxon_p=float(wilcoxon(a, b).pvalue),
        )
    ]


def wiki_shared_tests(study):
    """Compare final scores within seed, accounting for equal absolute ACC differences."""
    from scipy.stats import ttest_rel, wilcoxon

    results = []
    for metric in study["metrics"]:
        values = {(r["model"], int(r["seed"])): float(r[metric]) for r in study["rows"]}
        a, b = ([values[m, s] for s in study["seeds"]] for m in ("DCRN-A", "DFCN"))
        delta = [x - y for x, y in zip(a, b)]
        if metric == "acc":
            # Recover the integer difference in correctly assigned Wiki nodes.
            # Equal absolute counts must receive equal ranks.
            delta = [round(x * 2405) / 2405 for x in delta]
        row = paired_scores(study, "wiki", "DCRN-A", "DFCN", metric)
        row.update(
            min_pp=100 * min(delta),
            max_pp=100 * max(delta),
            paired_t_p=float(ttest_rel(a, b).pvalue) if any(delta) else 1.0,
            wilcoxon_p=float(wilcoxon(delta).pvalue) if any(delta) else 1.0,
        )
        results.append(row)
    return results


def wiki_peaks(peaks, study):
    """Compare final ACC with the label-selected epoch for each matched run."""
    from statistics import mean, pstdev

    final = {(r["model"], int(r["seed"])): 100 * float(r["acc"]) for r in study["rows"]}
    matched = {}
    for row in peaks:
        key = row["model"], int(row["seed"])
        epoch, peak = int(row["epoch"]), float(row["acc_pct"])
        if (
            row["dataset"] != "wiki"
            or key in matched
            or key not in final
            or not 0 < epoch <= 400
            or not final[key] - 0.005 <= peak <= 100
        ):
            raise ValueError("Invalid Wiki peak or seed")
        matched[key] = (epoch, peak)
    if matched.keys() != final.keys():
        raise ValueError("Incomplete Wiki peak history")
    summary = []
    for model in study["models"]:
        keys = [(model, s) for s in study["seeds"]]
        epochs, scores = zip(*(matched[k] for k in keys))
        summary.append(
            dict(
                model=model,
                n=len(keys),
                mean_best_epoch=mean(epochs),
                final_acc_pct=mean(final[k] for k in keys),
                best_acc_pct=mean(scores),
                best_sd_pct=pstdev(scores),
            )
        )
    return summary
