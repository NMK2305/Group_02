"""Check notebook settings, portable archives and the two edge selection rules."""

import hashlib
import io
import json
import shutil
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import torch
from scipy import sparse

from scripts.ablation_study import drop_edge_share, drop_edges
from scripts.build_notebooks import (
    BOOKS,
    REPORT_BOOK,
    KAGGLE_BOOK,
    BASELINE_BOOK,
    ROOT,
    training_source,
)
from scripts.package_submission import build
from scripts.training_workflows import locate_project


class SubmissionTests(unittest.TestCase):
    def test_submission_zip_and_nested_launch(self):
        with TemporaryDirectory() as tmp:
            package = build(Path(tmp) / "project.zip")
            with ZipFile(package) as bundle:
                hashes = json.loads(bundle.read("checksums.json"))
                self.assertFalse(
                    any(
                        p.startswith(
                            ("wandb/", "runs/", "data/", ".git/", "build/", "output/")
                        )
                        for p in hashes
                    )
                )
                for path, expected in hashes.items():
                    self.assertEqual(
                        hashlib.sha256(bundle.read(path)).hexdigest(), expected
                    )
            root = locate_project(package)
            try:
                with chdir(root / "notebooks/kaggle"):
                    restored = locate_project()
                    self.addCleanup(shutil.rmtree, restored)
                    self.assertTrue((restored / "configs/datasets.json").is_file())
                    self.assertEqual(
                        (root / "scripts/training_workflows.py").read_bytes(),
                        (ROOT / "scripts/training_workflows.py").read_bytes(),
                    )
            finally:
                shutil.rmtree(root)

    def test_github_training_without_project_or_upload(self):
        source = training_source("baselines")
        archive = io.BytesIO()
        prefix = "clustering-" + source["revision"] + "/"
        with ZipFile(archive, "w") as bundle:
            for name in source["github_files"]:
                bundle.write(ROOT / name, prefix + name)
            bundle.writestr(prefix + "unrelated.py", "unused")
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
            with patch(
                "urllib.request.urlopen", return_value=io.BytesIO(archive.getvalue())
            ) as fetch:
                project = locate_project(source=source)
            self.addCleanup(shutil.rmtree, project)
            self.assertIn(
                "eiwik1402/clustering/zip/" + source["revision"],
                fetch.call_args.args[0],
            )
            self.assertFalse((project / "unrelated.py").exists())
            for name in [*source["extensions"], *source["github_files"]]:
                self.assertEqual(
                    (project / name).read_bytes(), (ROOT / name).read_bytes()
                )
            source["github_files"]["configs/datasets.json"] = "wrong"
            with patch(
                "urllib.request.urlopen", return_value=io.BytesIO(archive.getvalue())
            ):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    locate_project(source=source)

    def test_plan_survives_review(self):
        for book in BOOKS:
            if book == REPORT_BOOK:
                continue
            with (
                self.subTest(book=book),
                TemporaryDirectory() as tmp,
                chdir(tmp),
                redirect_stdout(io.StringIO()),
            ):
                nb = json.loads((ROOT / "notebooks" / (book + ".ipynb")).read_text())
                state = {}
                prepare = Mock(side_effect=StopIteration)
                for cell in nb["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    if cell["id"] == "train":
                        state["prepare_training"] = prepare
                        with self.assertRaises(StopIteration):
                            exec("".join(cell["source"]), state)
                        break
                    exec("".join(cell["source"]), state)
                    if cell["id"] == "settings":
                        state["mode"] = "smoke"
                        if book == KAGGLE_BOOK:
                            state.update(study="wiki", scope="wiki")
                        if book == BASELINE_BOOK:
                            state.update(mode="formal", scope="pubmed+corafull")
                prepare.assert_called_once()
                self.assertIsNone(prepare.call_args.args[0])
                self.assertIn(
                    "src/data/download.py", prepare.call_args.args[4]["github_files"]
                )
                self.assertTrue(prepare.call_args.args[4]["extensions"])
                expected = (
                    ["wiki"]
                    if "wiki" in book
                    else ["amap"]
                    if "amap" in book
                    else ["pubmed", "corafull"]
                    if book == BASELINE_BOOK
                    else ["dblp"]
                )
                self.assertEqual(prepare.call_args.args[2], expected)

    def test_edge_budgets(self):
        graph = sparse.csr_matrix(
            np.ones((6, 6), dtype=np.float32) - np.eye(6, dtype=np.float32)
        )
        z = torch.tensor(
            [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [-1.0, 1.0]]
        )
        for rule in (drop_edge_share, drop_edges):
            selected, count = rule(graph, z, 0.2, random=False, seed=3)
            control, other = rule(graph, z, 0.2, random=True, seed=3)
            self.assertEqual(count, other)
            for matrix in [selected, control]:
                self.assertEqual(matrix.nnz, graph.nnz - count)
                if rule is drop_edge_share:
                    self.assertEqual((matrix - matrix.T).nnz, 0)
                    self.assertEqual(count, 6)
