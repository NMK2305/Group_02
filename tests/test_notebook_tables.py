"""Check the standalone notebook path without requiring Jupyter, a GPU or a network."""

import io
import json
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.build_notebooks import (
    BOOKS,
    ROOT,
    TABLE3,
    read,
    refresh,
    REPORT_BOOK,
    AMAP_BOOK,
    BASELINE_BOOK,
    ADDITIONAL,
    sources,
)
from scripts.notebook_tables import METRICS, formatted, summarize


def run_review(book):
    notebook = json.loads((ROOT / "notebooks" / (book + ".ipynb")).read_text())
    namespace = {"__name__": "__main__"}
    with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                exec(
                    compile("".join(cell["source"]), book + "/" + cell["id"], "exec"),
                    namespace,
                )
        output = Path.cwd() / "runs/notebook-tables" / Path(book).name
        if book == REPORT_BOOK:
            files = {
                p.relative_to(output).as_posix()
                for p in output.rglob("*.csv")
                if "reference" not in p.parts
            }
            with ZipFile(output / "recomputed_tables.zip") as archive:
                if (
                    archive.testzip()
                    or set(archive.namelist()) != files
                    or len(files) != 52
                    or not {
                        "report/table_XII.csv",
                        "report/table_XIV.csv",
                        "analysis/wiki_paired_tests.csv",
                        "analysis/wiki_peak_summary.csv",
                    }
                    <= files
                ):
                    raise AssertionError("Incomplete report bundle")
        for name, rows in namespace["tables"].items():
            if len(read(output / f"{name}-metrics.csv")) != len(rows) or len(
                read(output / f"{name}.csv")
            ) != len(formatted(rows)):
                raise AssertionError(f"Incomplete export in {book}/{name}")
    return namespace["tables"]


class NotebookTablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {book: run_review(book) for book in BOOKS}
        cls.report = cls.results[REPORT_BOOK]

    def test_bundles(self):
        refresh(check=True)
        books = {
            p.relative_to(ROOT / "notebooks").with_suffix("").as_posix()
            for p in (ROOT / "notebooks").rglob("*.ipynb")
            if ".ipynb_checkpoints" not in p.parts
        }
        self.assertEqual(books, set(BOOKS))
        for book, studies in BOOKS.items():
            self.assertEqual(list(self.results[book]), studies)
            for name in studies:
                if name in self.report:
                    self.assertEqual(self.results[book][name], self.report[name])

    def test_cells_documented_and_standalone(self):
        for name in BOOKS:
            nb = json.loads((ROOT / "notebooks" / (name + ".ipynb")).read_text())
            cells = nb["cells"]
            self.assertEqual(len(set(c["id"] for c in cells)), len(cells))
            for i, cell in enumerate(cells):
                if cell["cell_type"] == "code":
                    self.assertFalse(cell["outputs"])
                    self.assertEqual(cells[i - 1]["cell_type"], "markdown")
                    self.assertGreater(len("".join(cells[i - 1]["source"]).split()), 20)
                    self.assertNotIn("from scripts.", "".join(cell["source"]))

    def test_report_checks(self):
        from scripts.report_analysis import compare_core, rank_methods, wiki_tests

        data = sources()
        checks = dict(
            compare_core(data["main"], self.report["main"], data["author_curve"])
        )
        self.assertEqual(
            [
                round(r["mean_relative_error_pct"], 2)
                for r in checks["mean_relative_errors"]
            ],
            [20.81, 26.19],
        )
        winners = dict(rank_methods(data["full"], self.report["full"]))["metric_wins"]
        self.assertEqual([r["first_places"] for r in winners], [11, 8, 4, 1])
        row = wiki_tests(data["wiki"])[0]
        self.assertEqual(row["wins"], 4)
        self.assertEqual(
            [round(row[k], 2) for k in ("paired_t_p", "wilcoxon_p")], [0.14, 0.17]
        )

    def test_table3(self):
        for name, folder in [("main", "original"), ("full", "full")]:
            saved = read(TABLE3 / folder / "Table-3.csv")
            dataset, model = (
                ("Dataset", "Method") if name == "main" else ("dataset", "model")
            )
            metrics = (
                ["ACC (%)", "NMI (%)", "ARI (%)", "Macro F1 (%)"]
                if name == "main"
                else METRICS
            )
            expected = {
                (r[dataset].lower(), r[model]): [r[k] for k in metrics] for r in saved
            }
            actual = {
                (r["dataset"], r["model"]): [r[m] for m in METRICS]
                for r in formatted(self.report[name])
            }
            self.assertEqual(actual, expected)
        finish = self.results[BASELINE_BOOK]["large_graphs"]
        self.assertEqual(len(finish), 22 * len(METRICS))
        for r in finish:
            self.assertIn(r, self.report["full"])

    def test_large_graph_scope_and_filtered_exports(self):
        from scripts.training_workflows import baseline_plan, export_baselines
        from scripts.table3_run import fingerprint

        with TemporaryDirectory() as tmp:
            previous = Path(tmp)
            legacy = previous / "formal/pubmed/0"
            legacy.mkdir(parents=True)
            models = baseline_plan(["SDCN"], ADDITIONAL)
            self.assertEqual(models, ["AE", "SDCN", "SDCN-Q"])
            self.assertEqual(baseline_plan([], ADDITIONAL), ADDITIONAL)
            with self.assertRaises(ValueError):
                baseline_plan(["SDCN-Q"], ADDITIONAL)
            archive = previous / "pubmed.zip"
            archive.write_bytes(b"previous complete archive")
            specs = json.loads((ROOT / "configs/datasets.json").read_text())
            for row in sources()["large_graphs"]["rows"]:
                if (
                    row["dataset"] == "pubmed"
                    and int(row["seed"]) == 0
                    and row["model"] in models
                ):
                    record = dict(
                        model=row["model"],
                        scores={k: row[k] for k in METRICS},
                        arrays_sha256="unused",
                        meta=dict(
                            dataset="pubmed",
                            seed=0,
                            config=dict(smoke=False),
                            dataset_sha256=specs["pubmed"]["sha256"],
                            source=fingerprint(),
                        ),
                    )
                    (legacy / (row["model"] + ".json")).write_text(json.dumps(record))
            self.assertEqual(
                len(
                    export_baselines(
                        previous,
                        "pubmed",
                        [0],
                        models,
                        "formal",
                        False,
                        specs["pubmed"]["sha256"],
                    )
                ),
                3,
            )
            self.assertEqual(archive.read_bytes(), b"previous complete archive")

    def test_amap(self):
        for name in ("joint", "final", "followup"):
            file = "followup" if name == "followup" else "summary"
            stage = "joint" if name == "joint" else "final"
            saved = read(TABLE3 / f"analysis/amap_colab_full/{file}.csv")
            expected = {
                (r["arm"], r["metric"]): r for r in saved if r["stage"] == stage
            }
            rows = self.results[AMAP_BOOK][name]
            self.assertEqual(len(rows), len(expected))
            for r in rows:
                ref = expected[r["model"], r["metric"]]
                for key in ("n", "mean_pct", "sd_pct", "delta_pp", "wins"):
                    if ref[key]:
                        self.assertAlmostEqual(r[key], float(ref[key]), places=8)

    def test_report_cohorts(self):
        for name, n in (
            ("propagation", 10),
            ("view", 3),
            ("correlation_ten", 10),
            ("edges", 10),
            ("selection", 10),
        ):
            self.assertEqual({r["n"] for r in self.report[name]}, {n})
        wiki = {
            r["model"]: round(r["mean_pct"], 2)
            for r in self.report["wiki_attributes"] + self.report["wiki_shared"]
            if r["metric"] == "acc"
        }
        self.assertEqual(wiki, {"K-Means": 31.28, "DFCN": 44.87, "DCRN-A": 44.03})
        self.assertNotIn("wiki", self.report)
        self.assertNotIn("correlation", self.report)

    def test_shared_wiki_diagnostics(self):
        from scripts.report_analysis import wiki_shared_tests, wiki_peaks
        from scripts.build_notebooks import REPORT

        study = sources()["wiki_shared"]
        peaks = read(REPORT / "wiki_shared_peaks.csv")
        stats = wiki_shared_tests(study)
        self.assertEqual(len(stats), 4)
        self.assertEqual(stats[0]["wins"], 4)
        self.assertAlmostEqual(stats[0]["paired_t_p"], 0.20743683, places=7)
        self.assertAlmostEqual(stats[0]["wilcoxon_p"], 0.314453125)
        summary = wiki_peaks(peaks, study)
        self.assertEqual([round(r["best_acc_pct"], 2) for r in summary], [48.69, 50.88])
        self.assertEqual([r["mean_best_epoch"] for r in summary], [94, 64])
        for bad in [peaks[:-1], peaks + [peaks[0]]]:
            with self.assertRaises(ValueError):
                wiki_peaks(bad, study)
        self.assertEqual(len(read(REPORT / "wiki_shared_geometry.csv")), 6)

    def test_invalid_measurements(self):
        row = dict(dataset="amap", model="test", seed=0, acc=0.5)
        for rows in (
            [],
            [row, row],
            [dict(row, seed=1)],
            [dict(row, acc="nan")],
            [dict(row, acc=1.1)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows, ["amap"], ["test"], [0], metrics=["acc"])
