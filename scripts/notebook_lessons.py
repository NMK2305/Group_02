"""Study questions, interpretation and executable cells for the submission notebooks."""

import base64
import hashlib
import inspect
import json
import zlib
import zipfile
from textwrap import dedent

from scripts import notebook_tables as tables
from scripts import report_analysis as analysis
from scripts import training_workflows as training
from scripts.report_views import report_views
from scripts.notebook_tables import show_table, write_rows


def functions(*items):
    """Inline the same readable definitions used and tested by the Python modules."""
    return "\n\n".join(inspect.getsource(fn).strip() for fn in items)


def load_measurements(payload, checksum):
    """Check the compressed JSON before reading any scores."""
    data = zlib.decompress(base64.b64decode(payload, validate=True))
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(
            "The measurement bundle changed. Restore the supplied notebook."
        )
    return json.loads(data)


def export_checks(groups, destination, show=True):
    """Save full precision and round only the numbers displayed on screen."""
    paths = []
    for name, rows in groups:
        paths.append(destination / (name + ".csv"))
        write_rows(paths[-1], rows)
        if show and len(rows) <= 25:
            preview = [
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                for row in rows
            ]
            show_table(name.replace("_", " ").title(), preview)
        else:
            print(name, len(rows), "rows saved")
    return paths


def bundle_tables(folder, paths):
    """Exclude unrelated files from previous runs and verify the archive."""
    archive = folder / "recomputed_tables.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(paths):
            bundle.write(path, path.relative_to(folder))
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() or len(bundle.namelist()) != len(paths):
            raise ValueError("Invalid result archive")
    print(f"Saved {len(paths)} CSV files in {archive}")


def wiki_reference(inputs, folder):
    """Keep the two historical exhibits outside the recomputed table archive."""
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / "geometry_as_reported.csv", inputs["geometry"])
    show_table("Transcribed from the report · Wiki geometry", inputs["geometry"])
    image = base64.b64decode(inputs["figure"])
    (folder / "accuracy_as_reported.png").write_bytes(image)
    try:
        from IPython.display import Image, display
    except ImportError:
        return
    display(Image(data=image))


class Notebook:
    def __init__(self, title, question):
        self.cells = []
        self.markdown("objective", f"# {title}\n\n{question}")

    def markdown(self, key, text):
        self.cells.append(
            dict(
                cell_type="markdown",
                id=key,
                metadata={},
                source=dedent(text).strip().splitlines(True),
            )
        )

    def lesson(self, key, title, explanation, code, *, collapse=False):
        self.markdown(key + "-notes", f"## {title}\n\n{explanation}")
        code = dedent(code).strip()
        compile(code, key, "exec")
        meta = (
            {"jupyter": {"source_hidden": True}, "colab": {"collapsed": True}}
            if collapse
            else {}
        )
        self.cells.append(
            dict(
                cell_type="code",
                id=key,
                metadata=meta,
                source=code.splitlines(True),
                outputs=[],
                execution_count=None,
            )
        )

    def document(self):
        return dict(
            nbformat=4,
            nbformat_minor=5,
            metadata=dict(
                kernelspec=dict(
                    name="python3", display_name="Python 3", language="python"
                )
            ),
            cells=self.cells,
        )


def review(book, name, subjects, inputs, settings, options, report):
    explanation = (
        "Choose **Run all** in Python 3.11 or later. Review uses the embedded seed measurements offline. "
        "It needs no GPU, tracking account or project checkout. "
    )
    if not report:
        explanation += (
            "For training in Colab, leave `package = None` and enable Internet access. "
            "The notebook retrieves the shared code from [GitHub](https://github.com/eiwik1402/clustering) "
            "and downloads the selected inputs automatically. "
        )
    if "wiki" in subjects:
        explanation += "The paired tests require SciPy. "
    explanation += (
        "The output folder is relative to the kernel's working directory. "
        "The final review cell bundles the recalculated CSV files for download. "
        + options
    )
    book.lesson(
        "settings",
        "Choose the run and output location",
        explanation,
        'from pathlib import Path\n\nmode = "review"\n'
        + f'output = Path("runs/notebook-tables") / "{name}"\n'
        + settings,
    )
    data = json.dumps(inputs, separators=(",", ":")).encode()
    payload = base64.b64encode(zlib.compress(data, 9)).decode()
    book.lesson(
        "measurements",
        "Read the saved observations",
        (
            "The compressed JSON includes the study-specific Python modules under `inputs['training']['extensions']`. "
            "Review reads these as text. Only training writes them into the temporary project. "
            if not report
            else ""
        )
        + "The function verifies the SHA-256 digest before decoding the records. "
        "Each observation has a graph, method and seed. Scores are fractions. Published reference means are percentages. "
        "The number printed for each study counts observations, including any reused controls.",
        "import base64, hashlib, json, zlib\n\n"
        + functions(load_measurements)
        + f'\n\ninputs = load_measurements(\n    "{payload}",\n    "{hashlib.sha256(data).hexdigest()}",\n)\n'
        + f"studies = {{key: inputs[key] for key in {subjects!r}}}\n"
        + 'for name, cohort in studies.items():\n    print(name, len(cohort["rows"]), "observations")',
        collapse=True,
    )
    book.lesson(
        "aggregate",
        "Check seed coverage and estimate performance",
        "Build one group per graph and method. Reject missing, duplicate or out-of-range observations before averaging. "
        "ACC and macro F1 use matched cluster labels. NMI and ARI compare partitions directly. ARI can be negative. "
        "Convert to percentages once, then compute the mean and population standard deviation. For paired comparisons subtract "
        "the reference within each seed. A win requires a strictly positive difference.",
        "from collections import Counter, defaultdict\nfrom statistics import mean, pstdev\nimport csv, math, zipfile\nfrom html import escape\n"
        + f"METRICS = {tables.METRICS!r}\n\n"
        + functions(tables.summarize, analysis.paired_scores),
    )
    book.lesson(
        "format",
        "Prepare readable tables and numeric exports",
        "Group the four metrics on one row for reading. Keep the full precision in a separate CSV so small differences "
        "survive subsequent comparisons. The HTML renderer escapes labels and shows all rows. Longer diagnostic lists are "
        "written in full with a row count in the notebook.",
        functions(
            tables.formatted, tables.write_rows, tables.show_table, export_checks
        ),
    )
    book.lesson(
        "estimate",
        "Rebuild the experimental tables",
        "Match each available paper mean by graph, method and metric. The signed gap is measured minus published in percentage points. "
        "Absolute relative error divides its magnitude by the absolute paper score. Each study produces a display CSV and a numeric "
        "metrics CSV. Studies with overlapping seeds stay separate. "
        + (
            "The report layout follows below. The first two tables show the main and Wiki results."
            if report
            else "Check the sample counts before comparing effects across studies."
        ),
        functions(tables.rebuild)
        + f"\n\ntables = rebuild(studies, output, show={not report})\ncheck_files = []"
        + (
            '\nfor name in ("main", "wiki"):\n    show_table(name, formatted(tables[name]))'
            if report
            else ""
        ),
    )
    if report:
        book.lesson(
            "layout",
            "Match the report tables",
            "Pivot ACC by graph and method, retain all four metrics for the propagation comparison and join the AMAP scores "
            "before and after adaptation by treatment. The edge comparison counts each undirected pair once. Together with "
            "the main and Wiki tables above, these nine views cover eleven experimental tables.",
            functions(report_views)
            + '\n\ncheck_files += export_checks(report_views(tables, inputs["edge_counts"]), output / "report")',
        )


def interpret(book, subjects):
    if "main" in subjects:
        book.lesson(
            "core",
            "Quantify the reproduction gap",
            "Average the six relative ACC errors and then all 24 metric errors with equal weight. Compare DCRN-A with "
            "DFCN and raw K-means on identical seeds. The separate DBLP check uses seed 3 from a CPU run of the authors’ program. "
            "Exclude initialization when searching the 400 epochs for a label-selected maximum.",
            functions(analysis.compare_core)
            + '\n\ncheck_files += export_checks(compare_core(studies["main"], tables["main"], inputs["author_curve"]), output / "analysis")',
        )
    if "joint" in subjects:
        book.lesson(
            "interventions",
            "Separate initial gains from final effects",
            "The original fixed-checkpoint comparison rescales the graph branch without updating weights. The seven subsequent "
            "configurations use a new control. Compare each intervention to its stated reference on seeds 0–2, 3–9 and 0–9. "
            "The pilot is contained in the full sample. The additional PCA plus row normalization comparison against the raw control changes two factors. Inspect the largest cluster share alongside accuracy. The move from a "
            "single graph to a two-view average also changes the readout, so a decline cannot be attributed solely to optimization.",
            functions(analysis.compare_amap)
            + '\n\ncheck_files += export_checks(compare_amap(studies, inputs["cluster_shares"]), output / "analysis")',
        )
    if "propagation" in subjects:
        book.lesson(
            "components",
            "Check the ablations and edge counts",
            "Baseline-S reduces sample correlations, Baseline-F reduces feature correlations and Baseline-D combines both. "
            "Baseline-P adds propagation alone. DCRN-A combines both reductions with propagation. The view variant applies "
            "propagation to each view. The correlation study uses eight matched seeds, the view comparison uses three and "
            "the propagation and edge studies use ten. Compare within each study. For the edge study, Edge-10 and Random-E10 remove the same number of existing edges. A node-based deletion quota and a fixed fraction "
            "of edges can remove very different numbers of adjacency entries.",
            functions(analysis.compare_components)
            + """

component_checks = compare_components(studies)
removals = [dict(row, removed_pct=100 * row["removed"] / row["adjacency_entries"])
            for row in inputs["link_removal"]]
check_files += export_checks([("component_effects", component_checks), ("removed_entries", removals)], output / "analysis")""",
        )
    if "full" in subjects:
        book.lesson(
            "ranking",
            "Rank all fourteen methods",
            "Rank unrounded means within each graph and metric. Count tied winners independently. The full table includes "
            "the three main methods, so avoid adding their observations again. SDCN and SDCN-Q are two outputs of one fit. "
            "The final comparison checks the DCRN-A and MVGRL ACC differences across paired seeds.",
            functions(analysis.rank_methods)
            + '\n\ncheck_files += export_checks(rank_methods(studies["full"], tables["full"]), output / "analysis")',
        )
    if "wiki" in subjects:
        book.lesson(
            "transfer",
            "Test the Wiki accuracy difference",
            "Use the ten matched DCRN-A and DFCN endpoints in seed order. The paired t test concerns the mean difference "
            "and the signed-rank test uses ranks of nonzero absolute differences. Both tests are two-sided. A large p-value "
            "does not establish equivalence. The class counts help explain why macro F1 and node-level accuracy can differ.",
            functions(analysis.wiki_tests)
            + """

counts = inputs["class_counts"]
assert len(counts) == 17 and sum(int(r["nodes"]) for r in counts) == 2405
check_files += export_checks([("wiki_paired_tests", wiki_tests(studies["wiki"])), ("wiki_class_counts", counts)], output / "analysis")""",
        )
        book.lesson(
            "reference",
            "Inspect the archived Wiki figure and geometry",
            "**Reference only.** The original chart and the reported means and deviations are preserved here. The per-seed "
            "embeddings and intermediate ACC observations were unavailable. The geometry measures require the actual embedding "
            "and partition. A fresh Wiki run records those measurements every ten epochs for ACC and at the endpoint for geometry. "
            "These exhibits stay outside the recalculated archive.",
            functions(wiki_reference)
            + '\n\nwiki_reference(inputs, output / "reference")',
        )
    book.lesson(
        "export",
        "Save the verified CSV archive",
        "Collect the study tables and the numerical checks in a single ZIP. The dataset dimensions come from the graph registry. "
        "Download the ZIP before leaving a temporary runtime. A fresh training run writes to a separate directory.",
        functions(bundle_tables)
        + """

write_rows(output / "analysis/dataset_dimensions.csv", inputs["dataset_dimensions"])
paths = [output / f"{name}{suffix}.csv" for name in studies for suffix in ("", "-metrics")]
paths += check_files + [output / "analysis/dataset_dimensions.csv"]
bundle_tables(output, paths)""",
    )


def training_cells(book, kind):
    t = training
    book.lesson(
        "runtime",
        "Prepare optional training",
        "Review skips this setup. Training in a fresh runtime downloads a pinned [repository revision]"
        "(https://github.com/eiwik1402/clustering/tree/438a84fda3ecd35f64cd8ab39211aee3c638d4d2). "
        "Each required file is verified against its expected digest. The notebook supplies additional modules "
        "absent from that revision. To inspect one, print its source from `inputs['training']['extensions']`. "
        "An explicit local project folder or archive also works offline with the required data. Use a writable, persistent "
        "training directory to resume with the same hardware and library versions. The loader verifies graph checksums and "
        "downloads missing datasets. Each job runs in a separate Python process and stops on failure.",
        "import subprocess, sys, tempfile\n\n"
        + functions(
            t.fetch_training_project,
            t.locate_project,
            t.writable_project,
            t.prepare_training,
            t.run_module,
            t.read_records,
        ),
    )
    if kind in ("main", "wiki", "kaggle"):
        book.lesson(
            "paired",
            "Train from a shared initialization",
            "For each graph and seed, pretrain the attribute and graph encoders, fit the joint representation, then initialize "
            "both models from the same saved weights. The full schedule uses 30 independent, 100 joint and 400 fine-tuning epochs. "
            "The raw-feature K-means control uses 20 starts and ten seeds in formal mode. The short check fits the two neural models only.",
            functions(t.train_paired),
        )
        if kind != "main":
            book.lesson(
                "geometry",
                "Collect clean evaluation snapshots",
                "After every ten updates, re-encode clean Wiki features and cluster with the same seed. DCRN averages masked and "
                "diffused views. Match observation epochs across seeds before drawing the mean curve. At the final step, compute "
                "silhouette, Davies–Bouldin and Calinski–Harabasz scores from predicted clusters. Higher is better except for Davies–Bouldin.",
                functions(t.wiki_diagnostics, t.plot_accuracy),
            )
        code = functions(t.fit_comparison)
        if kind == "main":
            code = code.split('    if study == "wiki":')[0].strip()
        action = "fit_comparison(root, destination, device, study, graphs, chosen_seeds, mode)"
        prep = 'available = studies[study]["datasets"]'
    elif kind == "amap":
        book.lesson(
            "pretraining",
            "Run the seven AMAP configurations",
            "Verify the public checkpoint before loading it. The control uses 745 raw attributes. Interventions vary PCA-100, "
            "row normalization during pretraining and center initialization, branch norm balancing or the published weights. "
            "The latter are reused across seeds. Preserve scores and assignments at both measurement times and verify the ZIP.",
            functions(t.train_amap),
        )
        code = functions(t.fit_interventions)
        action = 'fit_interventions(root, destination, device, mode, studies["final"])'
        prep = 'available = ["amap"]'
    elif kind == "components":
        book.lesson(
            "controlled",
            "Isolate the ablation studies",
            "Project attributes to 50 dimensions on DBLP and 100 elsewhere. Within each study reuse a joint checkpoint per graph. "
            "The full protocol fits the attribute encoder for 100 epochs, graph encoder for 50 and joint model for 100. "
            "Record 400 updates with accuracy checks every ten steps. Selecting a peak uses labels and is diagnostic only. "
            "The final score uses the last training pass before the last parameter update. The authors’ implementation is a separate archived comparator.",
            functions(t.train_ablations),
        )
        code = functions(t.fit_components)
        prep = """choices = ["propagation", "correlation", "edges"]
selected = choices if experiment == "all" else [experiment]
if not set(selected) <= set(choices):
    raise ValueError(f"Choose an experiment from {choices}")
available = list(dict.fromkeys(d for name in selected for d in studies[name]["datasets"]))"""
        action = 'fit_components(root, destination, device, studies, selected, graphs[0] if len(graphs)==1 else "all", mode)'
    else:
        book.lesson(
            "dependencies",
            "Select training methods and their dependencies",
            "DEC, IDEC and SDCN need the AE initialization. SDCN produces graph and assignment predictions in one run. "
            "Choose SDCN to get both. Enable GPU acceleration before starting a large run. Each graph finishes independently so "
            "a later interruption leaves earlier outputs available.",
            functions(t.baseline_plan, t.train_baselines),
        )
        book.lesson(
            "archive",
            "Verify the new graph outputs",
            "Check the model, graph digest, source fingerprint, seed and schedule in each record. A complete graph has 110 readouts. "
            "Verify each associated array against its digest and reopen the temporary archive before replacing a completed ZIP. "
            "Filtered or smoke runs return just the selected scores and preserve any previous complete archive.",
            functions(t.export_baselines),
        )
        code = functions(t.fit_baselines)
        action = 'fit_baselines(root, destination, device, graphs, chosen_seeds, methods, mode, studies["full"])'
        prep = 'available = studies["full"]["datasets"]'
    modes = (
        ("review", "smoke", "pilot", "full")
        if kind == "amap"
        else ("review", "smoke", "formal")
    )
    plan = f'\n\nif mode not in {modes!r}:\n    raise ValueError("Unknown mode")\nif mode != "review":\n'
    plan += "    " + prep.replace("\n", "\n    ") + "\n"
    plan += """    graphs = available if scope == "all" else [scope]
"""
    if kind == "baselines":
        plan += """    if scope == "pubmed+corafull":
        graphs = ["pubmed", "corafull"]
"""
    plan += """    if not set(graphs).issubset(available):
        raise ValueError(f"Choose a graph from {available}")
    if mode == "smoke":
        graphs = graphs[:1]
"""
    if kind in ("main", "wiki", "kaggle", "baselines"):
        plan += """    chosen_seeds = [0] if mode == "smoke" else list(seeds)
    if not chosen_seeds or len(set(chosen_seeds)) != len(chosen_seeds) or not set(chosen_seeds) <= set(range(10)):
        raise ValueError("Select distinct seeds from 0 to 9")
"""
    plan += (
        """    location = Path(training_directory) / ("short_check" if mode == "smoke" else "experiment")
    root, destination, device = prepare_training(package, location, graphs, mode, inputs["training"])
    """
        + action
    )
    book.lesson(
        "train",
        "Run the selected schedule and validate new results",
        "Check the mode and graph selection before requesting any data. Smoke uses the first selected graph and seed zero. "
        "Recalculate means from the new records, storing them separately from the archived review. "
        + {
            "components": "The view comparison reuses the matching propagation controls. The peak table uses only the new model histories.",
            "baselines": "Only complete ten-seed runs add the three archived core methods to the new results.",
            "amap": "Re-evaluate the two branches, fusion and norm matching from the new control checkpoint as a separate diagnostic.",
        }.get(
            kind,
            "The signed difference uses DFCN as the paired reference. Reuse the same output directory to resume interrupted work.",
        ),
        code + plan,
    )
