"""Refresh offline notebook inputs and verify the published tables without training."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

from scripts.notebook_tables import METRICS, summarize

ROOT = Path(__file__).resolve().parents[1]
TABLE3 = ROOT / "results/table3"
REPORT = ROOT / "results/report"
GRAPHS = ["dblp", "cite", "acm", "amap", "pubmed", "corafull"]
CORE = ["K-Means", "DFCN", "DCRN-A"]
ADDITIONAL = [
    "AE",
    "DEC",
    "IDEC",
    "GAE",
    "VGAE",
    "ARGA",
    "ARVGA",
    "SDCN",
    "DAEGC",
    "MVGRL",
    "SDCN-Q",
]
ARMS = [
    "control",
    "balanced_fusion",
    "pca",
    "row_normalization",
    "pca_row_normalization",
    "published_weights",
    "pca_row_balanced",
]
MATCH = dict(
    balanced_fusion="control",
    pca="control",
    row_normalization="control",
    pca_row_normalization="pca",
    published_weights="pca_row_normalization",
    pca_row_balanced="pca_row_normalization",
)
REPORT_BOOK = "00_reproduce_report"
CORE_BOOK = "01_main_clustering_comparison"
AMAP_BOOK = "02_amap_pretraining_and_fusion"
PROPAGATION_BOOK = "03_propagation_ablation"
CORRELATION_BOOK = "04_correlation_ablation"
EDGE_BOOK = "05_edge_removal"
BASELINE_BOOK = "06_full_baseline_comparison"
WIKI_BOOK = "07_wiki_transfer"
SHARED_BOOK = "08_wiki_shared_pretraining"

BOOKS = {
    CORE_BOOK: ["main"],
    AMAP_BOOK: ["branches", "fixed", "joint", "final", "followup"],
    PROPAGATION_BOOK: ["propagation", "view", "selection"],
    CORRELATION_BOOK: ["correlation_ten", "correlation"],
    EDGE_BOOK: ["edges"],
    SHARED_BOOK: ["wiki_shared", "wiki_attributes"],
    BASELINE_BOOK: ["full", "large_graphs"],
    WIKI_BOOK: ["wiki"],
    REPORT_BOOK: [
        "main",
        "branches",
        "fixed",
        "joint",
        "final",
        "propagation",
        "view",
        "selection",
        "correlation_ten",
        "edges",
        "full",
        "wiki_shared",
        "wiki_attributes",
    ],
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def study(
    rows,
    datasets,
    models,
    n=10,
    *,
    references=None,
    metrics=METRICS,
    start=0,
    paper=None,
):
    fields = ("dataset", "model", "seed", *metrics)
    data = dict(
        rows=[{k: r[k] for k in fields} for r in rows],
        datasets=datasets,
        models=models,
        seeds=list(range(start, n)),
        metrics=metrics,
        references=references,
    )
    summarize(**data)
    if paper:
        data["paper"] = {}
        for r in paper:
            d, m = r["dataset"], r["model"]
            if d in datasets and m in models:
                data["paper"].setdefault(d, {}).setdefault(m, {})[r["metric"]] = float(
                    r["mean_pct"]
                )
    return data


def sources():
    """Keep the main, aligned ablation, Wiki and AMAP cohorts separate."""
    original = TABLE3 / "original"
    full = TABLE3 / "full"
    index = json.loads((full / "index.json").read_text())
    if (
        hashlib.sha256((full / "endpoints.csv").read_bytes()).hexdigest()
        != index["files"]["endpoints.csv"]
    ):
        raise ValueError("Full endpoint file does not match the frozen index")
    core = read(original / "endpoints.csv") + read(original / "attributes.csv")
    all_rows = read(full / "endpoints.csv")
    key_fields = ("dataset", "model", "seed", *METRICS)

    def measurements(records):
        return {
            tuple(row[k] if k not in METRICS else float(row[k]) for k in key_fields)
            for row in records
        }

    if measurements(core) != measurements(r for r in all_rows if r["model"] in CORE):
        raise ValueError(
            "The extended comparison must reuse the original 180 endpoints"
        )
    paper = read(ROOT / "configs/table3.csv")
    data = {
        "main": study(core, GRAPHS, CORE, paper=paper, references={"DCRN-A": "DFCN"}),
        "full": study(all_rows, GRAPHS, CORE + ADDITIONAL, paper=paper),
        "large_graphs": study(
            [
                r
                for r in all_rows
                if r["dataset"] in GRAPHS[-2:] and r["model"] in ADDITIONAL
            ],
            GRAPHS[-2:],
            ADDITIONAL,
            paper=paper,
        ),
    }
    runs = read(REPORT / "ablation_and_wiki_scores.csv")

    def cohort(name):
        return [r for r in runs if r["study"] == name]

    data["wiki"] = study(cohort("wiki"), ["wiki"], CORE, references={"DCRN-A": "DFCN"})
    data["wiki_attributes"] = study(
        [r for r in cohort("wiki") if r["model"] == "K-Means"], ["wiki"], ["K-Means"]
    )
    data["propagation"] = study(
        cohort("propagation"),
        GRAPHS[:4],
        ["DFCN", "Baseline-P", "Baseline-D", "DCRN-A"],
        references={"Baseline-P": "DFCN", "DCRN-A": "Baseline-D"},
        paper=[r for r in read(ROOT / "configs/paper_scores.csv") if r["table"] == "4"],
    )
    data["correlation"] = study(
        cohort("correlation"),
        GRAPHS[:4],
        ["DFCN", "Baseline-S", "Baseline-F", "Baseline-D"],
        n=8,
        references={"Baseline-D": "Baseline-S"},
    )
    extra = read(REPORT / "additional_seeds.csv")
    shared = [r for r in extra if r["study"] == "wiki_shared"]
    combined = cohort("correlation") + [r for r in extra if r["study"] == "correlation"]
    data["wiki_shared"] = study(
        shared, ["wiki"], ["DFCN", "DCRN-A"], references={"DCRN-A": "DFCN"}
    )
    data["correlation_ten"] = study(
        combined,
        GRAPHS[:4],
        data["correlation"]["models"],
        references={"Baseline-D": "Baseline-S"},
    )
    data["edges"] = study(
        cohort("edges"),
        ["dblp", "acm"],
        ["DCRN-A", "Random-10", "Edge-10", "Random-E10"],
        references={"Edge-10": "Random-E10"},
    )
    edge_counts = {}
    for ds in data["edges"]["datasets"]:
        removed = {
            int(r["links_removed"])
            for r in cohort("edges")
            if r["dataset"] == ds and r["model"] in ("Edge-10", "Random-E10")
        }
        if len(removed) != 1 or min(removed) % 2:
            raise ValueError(f"Edge controls do not match for {ds}")
        edge_counts[ds] = removed.pop() // 2
    data["edge_counts"] = edge_counts
    for seed in range(10):
        checkpoints = {
            r["checkpoint"]
            for r in cohort("wiki")
            if r["model"] != "K-Means" and int(r["seed"]) == seed
        }
        if len(checkpoints) != 1 or "" in checkpoints:
            raise ValueError(f"Unmatched Wiki checkpoint for seed {seed}")
    view = cohort("view") + [
        r
        for r in cohort("propagation")
        if r["model"] == "DCRN-A"
        and r["dataset"] in ("dblp", "amap")
        and int(r["seed"]) < 3
    ]
    for name, rows in [
        ("propagation", cohort("propagation")),
        ("view", view),
        ("correlation", combined),
        ("wiki_shared", shared),
        ("edges", cohort("edges")),
    ]:
        for d in {r["dataset"] for r in rows}:
            hashes = {r["checkpoint"] for r in rows if r["dataset"] == d}
            if len(hashes) != 1 or "" in hashes:
                raise ValueError(f"Unmatched checkpoints: {name}/{d}")
    data["view"] = study(
        view,
        ["dblp", "amap"],
        ["DCRN-A", "DCRN-A-V"],
        n=3,
        references={"DCRN-A-V": "DCRN-A"},
    )
    author = [
        dict(
            dataset=r["dataset"],
            seed=r["seed"],
            model="authors-" + label,
            acc=float(r[label + "_acc_pct"]) / 100,
        )
        for r in read(REPORT / "published_implementation_accuracy.csv")
        for label in ("final", "best")
    ]
    selection = [
        dict(dataset=r["dataset"], seed=r["seed"], model=label, acc=r[key])
        for r in cohort("propagation")
        if r["model"] == "DCRN-A"
        for label, key in [
            ("reproduction-final", "acc"),
            ("reproduction-best", "best_acc"),
        ]
    ]
    data["selection"] = study(
        selection + author,
        GRAPHS[:4],
        ["reproduction-final", "reproduction-best", "authors-final", "authors-best"],
        metrics=["acc"],
        references={
            "reproduction-best": "reproduction-final",
            "authors-best": "authors-final",
        },
    )
    branches = [
        dict(r, model=r["stage"])
        for r in read(TABLE3 / "diagnostics/amap.csv")
        if r["stage"] in ("ae", "igae", "fused")
    ]
    data["branches"] = study(
        branches, ["amap"], ["ae", "igae", "fused"], references={"fused": "igae"}
    )
    balance = [
        dict(r, model=r["condition"])
        for r in read(TABLE3 / "amap_balance.csv")
        if r["stage"] == "full"
    ]
    data["fixed"] = study(
        balance, ["amap"], ["original", "matched"], references={"matched": "original"}
    )
    gap = read(TABLE3 / "analysis/amap_colab_full/scores.csv")
    for name in ("joint", "final", "followup"):
        stage = "joint" if name == "joint" else "final"
        start = 3 if name == "followup" else 0
        rows = [
            dict(r, model=r["arm"], dataset="amap")
            for r in gap
            if r["stage"] == stage and int(r["seed"]) >= start
        ]
        data[name] = study(rows, ["amap"], ARMS, references=MATCH, start=start)

    data["cluster_shares"] = {
        arm: {
            stage: [
                float(r["largest_cluster_pct"])
                for r in gap
                if r["arm"] == arm and r["stage"] == stage
            ]
            for stage in ("joint", "final")
        }
        for arm in ARMS
    }
    curve = read(TABLE3 / "author/dblp-3.csv")
    if [int(r["epoch"]) for r in curve] != list(range(401)):
        raise ValueError("Expected 400 post-update measurements on DBLP")
    data["author_curve"] = [float(r["acc"]) for r in curve]
    data["link_removal"] = []
    datasets = json.loads((ROOT / "configs/datasets.json").read_text())
    for graph in GRAPHS[:4]:
        counts = {
            int(r["links_removed"])
            for r in cohort("propagation")
            if r["dataset"] == graph and r["model"] == "DCRN-A"
        }
        if len(counts) != 1:
            raise ValueError("Inconsistent edge-removal counts")
        data["link_removal"].append(
            dict(
                dataset=graph,
                model="DCRN-A",
                study="propagation",
                removed=counts.pop(),
                adjacency_entries=2 * datasets[graph]["edges"],
            )
        )
    for graph in data["edges"]["datasets"]:
        for method in data["edges"]["models"]:
            counts = {
                int(r["links_removed"])
                for r in cohort("edges")
                if r["dataset"] == graph and r["model"] == method
            }
            if len(counts) != 1:
                raise ValueError("Inconsistent removals in the matched edge study")
            data["link_removal"].append(
                dict(
                    dataset=graph,
                    model=method,
                    study="edges",
                    removed=counts.pop(),
                    adjacency_entries=2 * datasets[graph]["edges"],
                )
            )
    data["dataset_dimensions"] = [
        dict(
            dataset=ds,
            **{key: spec[key] for key in ("nodes", "features", "classes", "edges")},
        )
        for ds, spec in datasets.items()
    ]
    return data


DESCRIPTIONS = {
    REPORT_BOOK: (
        "report",
        "Reproduce the graph clustering report",
        "How closely does DCRN match the published benchmark? Rebuild the main and extended comparisons, AMAP diagnostics, controlled ablations and Wiki evaluation. Table XII uses all ten correlation seeds. Table XIV uses the shared Wiki checkpoint in notebook 08. Notebook 07 is a supplementary experiment.",
    ),
    CORE_BOOK: (
        "main",
        "Compare K-means, DFCN and DCRN",
        "Measure the effect of the dual correlation reduction network (DCRN-A) relative to the DFCN backbone and a raw-attribute control. Use ten seeds on each of six graphs. Only the neural models on DBLP use PCA-50. Compare final scores with the published means.",
    ),
    AMAP_BOOK: (
        "amap",
        "Investigate the AMAP accuracy gap",
        "Do improvements at pretraining persist after fine-tuning? Start with attribute, graph and fused embeddings from ten original checkpoints. Then test seven configurations in a separate run and check whether effects on three pilot seeds persist on seven additional seeds.",
    ),
    PROPAGATION_BOOK: (
        "components",
        "Separate dual correlation reduction from propagation",
        "Reproduce Table 4 on four graphs. Compare the two components separately and together. Test a different propagation target on two graphs, then compare final and label-selected scores with the authors’ implementation.",
    ),
    CORRELATION_BOOK: (
        "components",
        "Which correlation loss helps clustering?",
        "Compare sample and feature correlation reduction with their combination on four graphs. The report uses all ten seeds. The earlier eight-seed subset is included separately for comparison.",
    ),
    EDGE_BOOK: (
        "components",
        "Does cosine similarity help select edges to remove?",
        "This custom ablation separates the number of links removed from the choice of links. Compare cosine-based and random deletion under the same budget on DBLP and ACM.",
    ),
    SHARED_BOOK: (
        "components",
        "Report · Wiki with a single shared checkpoint",
        "Rebuild Table XIV with PCA-100 and one pretrained checkpoint for all seeds. Use the DBLP learning rate (0.0001), diffusion probability (0.2) and 17 clusters. Compare the two models under the same schedule. Notebook 07 trains a new checkpoint for each seed and evaluates clean inputs, so its scores must stay separate.",
    ),
    BASELINE_BOOK: (
        "baselines",
        "Compare fourteen graph clustering methods",
        "Rebuild the 840 endpoint comparison and inspect the 220 additional results on PUBMED and CORAFULL separately. Rank methods on each of four metrics before rounding. Optional training covers the eleven additional outputs. The main comparison notebook trains the other three.",
    ),
    WIKI_BOOK: (
        "wiki",
        "Supplement · Wiki with per-seed pretraining",
        "For the report’s Table XIV use notebook 08. This separate experiment fits a new checkpoint for each seed. Test the DBLP learning rate and diffusion setting on an unseen graph with 17 classes. The neural models share the same initial checkpoint within each seed. Compare their final cluster assignments and test the accuracy difference over ten pairs.",
    ),
}


def training_source(kind):
    """Pin shared sources to the public revision and supply only the missing modules."""
    public = [
        *sorted((ROOT / "src").rglob("*.py")),
        *sorted((ROOT / "configs").glob("*.json")),
    ]
    public.append(ROOT / "configs/paper_scores.csv")
    if kind != "baselines":
        public.extend(
            ROOT / "scripts" / f"{module}.py"
            for module in (
                "formal",
                "attribute_control",
                "validate_dblp",
                "diagnose_revised_dblp",
            )
        )
    modules = {
        "main": ["run_dcrn"],
        "wiki": ["run_dcrn", "wiki_evaluation"],
        "amap": [
            "run_dcrn",
            "amap_gap",
            "table3_trace",
            "table3_balance",
            "notebook_tables",
        ],
        "components": ["run_dcrn", "ablation_study", "notebook_tables"],
        "baselines": ["table3_run"],
    }
    extensions = [ROOT / "scripts" / f"{name}.py" for name in modules[kind]]
    if kind == "baselines":
        extensions.extend(sorted((ROOT / "baselines").glob("*.py")))
    return dict(
        revision="824d7fdc7358b2fc955867686f597d3d3f9a0cdc",
        github_files={
            path.relative_to(ROOT).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in public
        },
        extensions={
            path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
            for path in extensions
        },
    )


def notebook(key, data):
    from scripts.notebook_lessons import Notebook, review, interpret, training_cells

    kind, title, question = DESCRIPTIONS[key]
    book = Notebook(title, question)
    subjects = BOOKS[key]
    fields = list(subjects) + ["dataset_dimensions"]
    for study_name, extra in {
        "main": "author_curve",
        "joint": "cluster_shares",
        "edges": "edge_counts",
    }.items():
        if study_name in subjects:
            fields.append(extra)
    inputs = {k: data[k] for k in fields}
    if "propagation" in subjects or "edges" in subjects:
        inputs["link_removal"] = [
            r for r in data["link_removal"] if r["study"] in subjects
        ]
    if "wiki" in subjects:
        inputs.update(
            geometry=read(REPORT / "wiki_geometry_as_reported.csv"),
            class_counts=read(REPORT / "wiki_class_counts.csv"),
            figure=base64.b64encode(
                (REPORT / "wiki_accuracy_figure.png").read_bytes()
            ).decode(),
        )
    if "wiki_shared" in subjects:
        inputs.update(
            peaks=read(REPORT / "wiki_shared_peaks.csv"),
            geometry=read(REPORT / "wiki_shared_geometry.csv"),
            class_counts=read(REPORT / "wiki_class_counts.csv"),
            figure=base64.b64encode(
                (REPORT / "wiki_shared_accuracy.png").read_bytes()
            ).decode(),
        )
    settings = ""
    options = ""
    if kind != "report":
        inputs["training"] = training_source(kind)
        settings = 'package = None\ntraining_directory = Path("runs/training")\n'
        options = "Change mode to `smoke` for a short integration check. "
        if kind == "amap":
            options += "Use `pilot` for seeds 0–2 or `full` for seeds 0–9."
        else:
            options += "Use `formal` for full training. Scope accepts `all` or a lower-case dataset name. "
        settings += 'scope = "all"\n'
        if kind in {"main", "wiki", "baselines"}:
            settings += "seeds = list(range(10))\n"
        if kind in {"main", "wiki"}:
            settings += 'study = "wiki"\n' if kind == "wiki" else 'study = "main"\n'
        if kind == "baselines":
            options += 'Scope also accepts `pubmed+corafull`. Leave methods empty to run all families, or supply training names such as ["AE", "DEC"].'
            settings += "methods = []\n"
        if kind == "components":
            settings += f'experiment = "{subjects[0]}"\n'
    review(book, Path(key).name, subjects, inputs, settings, options, kind == "report")
    interpret(book, subjects, report=kind == "report")
    if kind != "report":
        training_cells(book, kind, shared=key == SHARED_BOOK)
    return book.document()


def refresh(check=False):
    data = sources()
    for key in BOOKS:
        path = ROOT / "notebooks" / (key + ".ipynb")
        content = json.dumps(notebook(key, data), ensure_ascii=False, indent=1) + "\n"
        if check:
            if not path.exists() or content != path.read_text(encoding="utf-8"):
                raise ValueError(f"Rebuild {path.name} from the current inputs")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    refresh(**vars(parser.parse_args()))
