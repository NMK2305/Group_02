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
    if "wiki" in subjects or "wiki_shared" in subjects:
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
            "The main results appear first. Table XIV below separates the raw Wiki control from the shared-checkpoint experiment."
            if report
            else "Check the sample counts before comparing effects across studies."
        ),
        functions(tables.rebuild)
        + f"\n\ntables = rebuild(studies, output, show={not report})\ncheck_files = []"
        + (
            '\nshow_table("Table VII · Main comparison", formatted(tables["main"]))'
            if report
            else ""
        ),
    )
    if report:
        book.lesson(
            "layout",
            "Match the report tables",
            "Pivot ACC by graph and method, retain all four metrics for the propagation comparison and join the AMAP scores "
            "before and after adaptation by treatment. The edge comparison counts each undirected pair once. Table XII uses all ten seeds. "
            "The fourteen-method benchmark is supplementary.",
            functions(report_views)
            + '\n\ncheck_files += export_checks(report_views(tables, inputs["edge_counts"]), output / "report")',
        )


FINDINGS = {
    "main": (
        "DCRN-A falls short of the paper by 40.64 ACC points on AMAP (39.30 versus 79.94). "
        "Its mean absolute relative ACC error across graphs is 20.81%. The DBLP author-code run shows why "
        "epoch selection matters. Its peak uses ground truth, so we compare final scores. Hardware, library "
        "versions, initialization and preprocessing also differ. The single CPU seed cannot separate their effects."
    ),
    "branches": (
        "PCA alone gained 10.60 ACC points on the pilot and lost 4.01 on the seven new seeds. "
        "PCA with row normalization reached 46.39% across ten seeds. Reusing the released checkpoint "
        "raised that to 53.69%, still 26.25 points below the paper. This is an initialization control. "
        "The same external weights are reused across seeds. The starting and final representations also differ, "
        "so the drop after pretraining cannot be attributed to optimization alone."
    ),
    "propagation": (
        "On DBLP, adding propagation to Baseline-D lowers final ACC from 76.45% to 65.41%. The authors’ "
        "implementation finishes at 74.82%. Our label-selected peak of 77.58% conceals the decline. "
        "Computing propagation separately for each view recovers 10.44 points on DBLP and 20.12 on AMAP "
        "in three paired seeds. The choice of representation in the propagation loss is a plausible source "
        "of the gap. The small sample limits how far this finding generalizes."
    ),
    "correlation_ten": (
        "Sample correlation reduction increases mean ACC over DFCN on all four graphs. Adding feature "
        "reduction to the sample loss changes CITE by only −0.03 points. On ACM the combined loss trails "
        "the feature loss alone by 0.40 points. Node ordering can affect the feature readout because it "
        "groups nodes by index. Testing permutations would help isolate this effect. The eight-seed table "
        "is a subset of the ten-seed experiment."
    ),
    "edges": (
        "At the same deletion budget, cosine selection beats random deletion by 1.48 ACC points on DBLP "
        "and trails it by 0.24 on ACM. One possible explanation is that a single noisy neighbor has a larger "
        "influence on a low-degree node. These two graphs differ in other ways as well. A density-controlled "
        "experiment would be needed to attribute the reversal to degree."
    ),
    "full": (
        "MVGRL leads 11 of the 24 graph–metric comparisons, DFCN leads eight, DAEGC four and DCRN-A one. "
        "The outcome depends on the graph and the metric. The original neural runs use PCA on DBLP while "
        "the additional methods receive the loader attributes. Preprocessing and schedule differences "
        "limit conclusions about the architectures alone."
    ),
    "wiki": (
        "Raw-attribute K-means reaches 31.28% ACC. DFCN reaches 44.01% and DCRN-A reaches 40.98%. "
        "DCRN-A wins four of ten pairs. The paired t test gives p ≈ 0.140. This sample leaves the size "
        "of the effect uncertain. The 17 classes have unequal sizes, so inspect macro F1 alongside ACC. "
        "The learning rate and diffusion setting came from DBLP. Transfer with other settings remains open."
    ),
    "wiki_shared": (
        "DFCN averages 44.87% ACC and DCRN-A 44.03%, with four DCRN-A wins out of ten. Both Wiki protocols "
        "favor DFCN on average. Their gaps differ, and changing PCA, pretraining and evaluation together "
        "prevents assigning that difference to a single factor. With 17 classes, class imbalance can affect "
        "the readout. A useful follow-up would vary the diffusion setting while fixing the checkpoint."
    ),
}


def interpret(book, subjects, report=False):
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
    if set(subjects) & {"propagation", "correlation", "edges", "wiki_shared"}:
        notes = {
            "propagation": "Baseline-P adds propagation to DFCN. Baseline-D applies both correlation terms. DCRN-A combines them. Compare propagation of the fused embedding with propagation on each view using three matched seeds. The latter changes the graph used by the loss.",
            "correlation": "Baseline-S reduces correlations across samples, Baseline-F across features, and Baseline-D combines both. Figure 5 does not give exact means for the single losses. Compare paired differences on each graph instead of inventing precise reference scores.",
            "edges": "DCRN-A and Random-10 use a per-node quota. Edge-10 and Random-E10 remove equal counts of existing edges. Each undirected link accounts for two adjacency entries. Only the matched comparison isolates the selection criterion.",
            "wiki_shared": "All seeds start from the same joint model. Paired wins describe variation during fine-tuning and clustering, excluding variation from repeated pretraining. No paper score exists for this graph.",
        }
        code = (
            functions(analysis.compare_components)
            + """
checks = [("component_effects", compare_components(studies))]
if "link_removal" in inputs:
    removals = [dict(row, removed_pct=100 * row["removed"] / row["adjacency_entries"])
                for row in inputs["link_removal"]]
    checks.append(("removed_entries", removals))
check_files += export_checks(checks, output / "analysis")"""
        )
        book.lesson(
            "components",
            "Compare matched seeds",
            " ".join(
                text
                for name, text in notes.items()
                if name in subjects
                or (name == "correlation" and "correlation_ten" in subjects)
            ),
            code,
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
    if "wiki_shared" in subjects:
        book.lesson(
            "wiki-final",
            "Table XIV · Wiki at the final epoch",
            "Read the two neural rows from the same PCA-100 checkpoint. The raw-feature K-means row is a separate CPU control "
            "from notebook 07. Its ten saved seeds give 31.28% ACC. The draft reports 31.14% for a control whose seed records "
            "could not be verified. Keep the archived control independent of both neural protocols.",
            """wiki_rows = formatted(tables["wiki_attributes"]) + formatted(tables["wiki_shared"])
check_files += export_checks([("table_XIV", wiki_rows)], output / "report")
show_table("Wiki class sizes", inputs["class_counts"])""",
        )
        book.lesson(
            "wiki-comparisons",
            "Check the four paired differences and peak selection",
            "Subtract DFCN from DCRN-A within each of ten seeds. Report two-sided paired t and Wilcoxon tests. "
            "ACC differences use counts of correct assignments among 2,405 nodes to preserve ties. "
            "The original Kaggle log printed each seed’s peak ACC to two decimals. Average these values separately. "
            "Selecting the maximum uses labels and can reverse the final ranking.",
            functions(analysis.wiki_shared_tests, analysis.wiki_peaks)
            + """

shared = studies["wiki_shared"]
counts = inputs["class_counts"]
assert len(counts) == 17 and sum(int(r["nodes"]) for r in counts) == 2405
checks = [("wiki_paired_tests", wiki_shared_tests(shared)),
          ("wiki_peak_summary", wiki_peaks(inputs["peaks"], shared)),
          ("wiki_peaks_by_seed", inputs["peaks"]), ("wiki_class_counts", counts)]
check_files += export_checks(checks, output / "analysis", show=False)
for label, rows in checks[:2]:
    show_table(label, [{k: round(v, 5) if isinstance(v, float) else v for k,v in r.items()} for r in rows])""",
        )
        book.lesson(
            "reference",
            "Compare the original learning curve and internal metrics",
            "These exhibits come from the [saved Kaggle run](https://github.com/eiwik1402/clustering/blob/824d7fd/notebooks/kaggle/05_new_dataset.ipynb). "
            "DCRN-A leads over roughly the first 150 epochs, then falls behind. Higher silhouette favors DFCN. Lower Davies–Bouldin "
            "and higher Calinski–Harabasz favor DCRN-A. The PNG and six reported summaries are archived separately in `reference/`. "
            "Notebook 08 in formal mode measures new curves and geometry from training.",
            functions(wiki_reference)
            + '\n\nwiki_reference(inputs, output / "reference")',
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
    if not report:
        book.markdown(
            "findings",
            "## Interpreting the archived results\n\n" + FINDINGS[subjects[0]],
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


def training_cells(book, kind, shared=False):
    t = training
    book.lesson(
        "runtime",
        "Prepare optional training",
        "Review skips this setup. Training in a fresh runtime downloads a pinned [repository revision]"
        "(https://github.com/eiwik1402/clustering/tree/824d7fdc7358b2fc955867686f597d3d3f9a0cdc). "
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
    if kind in ("main", "wiki"):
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
        prep = """selected = [experiment]
available = studies[experiment]["datasets"]"""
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
    if kind in ("main", "wiki", "baselines"):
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
            "components": (
                "The Wiki models share a pretraining cache. The next cell reads their per-seed histories and compares the final and peak scores."
                if shared
                else "Each study keeps its own pretraining cache. Only the propagation study also trains a view-specific variant and exports a peak table."
            ),
            "baselines": "Only complete ten-seed runs add the three archived core methods to the new results.",
            "amap": "Re-evaluate the two branches, fusion and norm matching from the new control checkpoint as a separate diagnostic.",
        }.get(
            kind,
            "The signed difference uses DFCN as the paired reference. Reuse the same output directory to resume interrupted work.",
        ),
        code + plan,
    )
    if shared:
        book.lesson(
            "fresh-wiki",
            "Inspect newly trained Wiki models",
            "In smoke or formal mode, use only the fresh training histories in this run. Plot mean accuracy at each evaluation "
            "and compute three internal scores from the final partition. A one-seed smoke run checks the pipeline. "
            "The formal schedule also fits the raw K-means control with 20 starts and computes paired tests across seeds. Review skips this cell.",
            functions(t.shared_wiki_history, t.plot_accuracy)
            + """

if mode != "review":
    folder = destination / "wiki_shared"
    fresh_seeds = [0] if mode == "smoke" else studies["wiki_shared"]["seeds"]
    fresh_rows = read_records(folder / "scores.csv")
    fresh = dict(studies["wiki_shared"], rows=fresh_rows, seeds=fresh_seeds)
    peaks, curves, geometry = shared_wiki_history(folder, fresh_seeds, fresh_rows)
    checks = [("peak_summary", wiki_peaks(peaks, fresh)), ("cluster_geometry", geometry)]
    if len(fresh_seeds) > 1:
        checks.append(("paired_tests", wiki_shared_tests(fresh)))
    paths = export_checks(checks, folder)
    paths += export_checks([("accuracy_by_epoch", curves), ("peaks_by_seed", peaks)], folder, show=False)
    plot_accuracy(curves, folder)
    paths += [folder / "scores.csv", folder / "tables/wiki_shared.csv", folder / "tables/wiki_shared-metrics.csv"]
    if mode == "formal":
        run_module(root, "scripts.attribute_control", "--datasets", "wiki", "--output", folder)
        control = dict(studies["wiki_attributes"], rows=read_records(folder / "attributes.csv"))
        raw = summarize(**control)
        neural = summarize(**fresh)
        paths += export_checks([("fresh_table_XIV", formatted(raw + neural))], folder)
        paths.append(folder / "attributes.csv")
    bundle_tables(folder, paths)""",
        )
