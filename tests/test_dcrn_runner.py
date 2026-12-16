"""Verify paired DCRN execution on a small in-memory fixture."""

import csv
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from scripts import run_dcrn
from src.data import DATASETS, GraphDataset
from src.diagnostics import _digest


class RunnerTest(unittest.TestCase):
    def test_shared_checkpoint_and_recorded_endpoint(self):
        spec = replace(DATASETS["acm"], nodes=12, features=5, classes=3, edges=11)
        graph = GraphDataset(
            spec,
            sparse.csr_matrix(
                np.random.default_rng(17).normal(size=(12, 5)), dtype=np.float32
            ),
            sparse.diags(
                [1, 1], [-1, 1], shape=(12, 12), format="csr", dtype=np.float32
            ),
            np.arange(12) % 3,
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = [
                "run_dcrn",
                "--dataset",
                "acm",
                "--seeds",
                "5",
                "--variants",
                "Baseline",
                "Baseline-P-D",
                "--smoke",
                "--output",
                tmp,
            ]
            with (
                patch("sys.argv", args),
                patch.object(run_dcrn, "load_dataset", return_value=graph),
                redirect_stdout(StringIO()),
            ):
                run_dcrn.main()
            with (root / "scores.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["variant"] for r in rows], ["Baseline", "Baseline-P-D"])
            folder = root / "seed-5"
            digest = _digest(folder / "joint.pt")
            for row in rows:
                trial = json.loads((folder / (row["variant"] + ".json")).read_text())
                self.assertEqual(trial["checkpoint_sha256"], digest)
                self.assertEqual(trial["source_sha256"], run_dcrn.source_digest())
                self.assertEqual(trial["config"]["lr"], 5e-5)
                self.assertEqual(trial["epoch"], 1)
                self.assertEqual(trial["pretraining"]["finetune_epochs"], 0)
                self.assertTrue(trial["smoke"])
                for metric, score in trial["scores"].items():
                    self.assertEqual(float(row[metric]), score)
