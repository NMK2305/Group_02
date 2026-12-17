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
    def setUp(self):
        spec = replace(DATASETS["acm"], nodes=12, features=5, classes=3, edges=11)
        self.graph = GraphDataset(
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

    def test_shared_checkpoint_and_recorded_endpoint(self):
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
                patch.object(run_dcrn, "load_dataset", return_value=self.graph),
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

    def test_paired_gamma_sweep_and_gradient_epochs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = [
                "run_dcrn",
                "--dataset",
                "acm",
                "--smoke",
                "--gamma",
                "0",
                "10",
                "--correlation-mode",
                "branches",
                "--propagation-mode",
                "layers",
                "--gradient-epochs",
                "1",
                "--output",
                tmp,
            ]
            with (
                patch("sys.argv", args),
                patch.object(run_dcrn, "load_dataset", return_value=self.graph),
                redirect_stdout(StringIO()),
            ):
                run_dcrn.main()
            with (root / "scores.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(row["gamma"]) for row in rows], [0, 10])
            self.assertEqual(len({row["checkpoint_sha256"] for row in rows}), 1)
            folder = root / "seed-0"
            snapshots = []
            for gamma in (0.0, 10.0):
                trial = json.loads(
                    (folder / f"gamma-{gamma}" / "Baseline-P-D.json").read_text()
                )
                self.assertEqual(trial["config"]["gamma"], gamma)
                self.assertEqual(
                    trial["config"]["branch_weights"], [0.01, 10, 0.5, 0.5]
                )
                self.assertEqual(trial["config"]["propagation_mode"], "layers")
                self.assertEqual(trial["correlation_mode"], "branches")
                (snapshot,) = trial["gradients"]
                self.assertEqual(snapshot["epoch"], 1)
                snapshots.append(snapshot)
            self.assertEqual(snapshots[0]["weighted_propagation"], 0)
            self.assertEqual(
                snapshots[0]["raw_propagation"], snapshots[1]["raw_propagation"]
            )
            self.assertAlmostEqual(
                snapshots[1]["weighted_propagation"],
                10 * snapshots[1]["raw_propagation"],
            )

    def test_reject_invalid_gamma_or_probe_schedule(self):
        for options in (
            ["--gamma", "1", "1"],
            ["--gamma", "-1"],
            ["--gamma", "nan"],
            ["--gamma", "0", "1", "--variants", "Baseline-D"],
            ["--gradient-epochs", "0"],
            ["--smoke", "--gradient-epochs", "2"],
        ):
            with (
                self.subTest(options=options),
                TemporaryDirectory() as tmp,
                patch("sys.argv", ["run_dcrn", "--output", tmp, *options]),
                patch("sys.stderr", StringIO()),
                self.assertRaises(SystemExit),
            ):
                run_dcrn.parse_args()
