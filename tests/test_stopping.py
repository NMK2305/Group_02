"""Check causal stopping decisions and paired experiment records."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

from src import diagnostics, stopping


class StoppingTests(unittest.TestCase):
    def setUp(self):
        self.checks = [
            dict(epoch=e, reconstruction=1.0, total=1.0, change=0.005, all_used=True)
            for e in range(5, 201, 5)
        ]

    def test_patience_and_no_future_information(self):
        # Flat losses after warmup, one sub-threshold gain, then a late improvement.
        self.checks[10]["reconstruction"] = 0.996
        self.checks[15]["reconstruction"] = 0.1
        for row in self.checks:
            row["total"] = 1 - row["epoch"] / 300
        results = stopping.decisions(self.checks, stopping.RULES)
        self.assertEqual(
            results["reconstruction"], dict(stop=75, selected=50, reason="plateau")
        )
        self.assertEqual(results["total"], dict(stop=200, selected=200, reason="cap"))
        self.assertEqual(results["stability"]["stop"], 60)
        self.assertEqual(results["fixed_short"]["selected"], 100)
        self.assertEqual(results["fixed_full"]["selected"], 200)
        with self.assertRaises(ValueError):
            stopping.decisions(self.checks[1:], stopping.RULES)

    def test_stability_resets_on_unused_center_or_assignment_change(self):
        self.checks[10]["all_used"] = False
        self.checks[13]["change"] = 0.02
        self.assertEqual(
            stopping.decisions(self.checks, stopping.RULES)["stability"]["stop"], 85
        )
        for row in self.checks:
            row["all_used"] = False
        self.assertEqual(
            stopping.decisions(self.checks, stopping.RULES)["stability"],
            dict(stop=200, selected=200, reason="cap"),
        )

    def test_label_changes_cannot_select_a_different_epoch(self):
        graph = SimpleNamespace(
            features=np.random.default_rng(2).normal(size=(12, 4)).astype(np.float32),
            adjacency=sparse.diags([np.ones(11)] * 2, [-1, 1], format="csr"),
            spec=SimpleNamespace(features=4, classes=2, sha256="fixture"),
            labels=np.arange(12) % 2,
        )
        with (
            TemporaryDirectory() as directory,
            patch.object(diagnostics, "PROJECT", Path(directory)),
            patch.object(diagnostics, "load_dataset", return_value=graph),
        ):
            trial = stopping.run_stopping(
                "dblp", 0, smoke=True, offline=True, output=directory
            )
            graph.labels = np.arange(12) // 6
            repeat = stopping.run_stopping(
                "dblp", 0, smoke=True, offline=True, output=directory
            )
            stored = json.loads(
                (Path(directory) / "stopping/smoke/dblp/seed-0.json").read_text()
            )
        self.assertEqual(trial["checks"], repeat["checks"])
        self.assertEqual(trial["choices"], stored["choices"])
        self.assertEqual(len(stopping.selection_rows([trial])), 5)
        self.assertEqual(len(stopping.stopping_summary([trial])), 5)
        for row in trial["checks"]:
            epoch = row["epoch"]
            losses = trial["losses"]["finetune"][max(0, epoch - 2) : epoch]
            self.assertAlmostEqual(row["total"], np.mean(losses))
        with self.assertRaises(ValueError):
            stopping.stopping_summary([trial, repeat])
        changed = deepcopy(trial)
        changed["choices"]["total"]["selected"] = 1
        with self.assertRaisesRegex(ValueError, "decisions"):
            stopping.selection_rows([changed])
        with patch("wandb.init") as init:
            run = init.return_value.__enter__.return_value
            stopping.log_stopping(trial)
            self.assertEqual(init.call_args.kwargs["mode"], "offline")
            self.assertEqual(run.log.call_count, 4)
            self.assertEqual(run.summary.update.call_count, 5)
