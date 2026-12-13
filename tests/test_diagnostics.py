"""Controlled comparisons of guidance, reconstruction and readout."""

import csv
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from src import diagnostics
from src.losses import soft_assignments
from src.train import TrainConfig, fine_tune, graph_tensors, train_dfcn


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(0).random((12, 4), dtype=np.float32)
        adj = sparse.diags([np.ones(11)] * 2, [-1, 1], format="csr")
        self.graph = SimpleNamespace(
            features=x,
            adjacency=adj,
            labels=np.arange(12) % 2,
            spec=replace(diagnostics.DATASETS["dblp"], nodes=12, features=4, classes=2),
        )
        self.x, self.adj = graph_tensors(x, adj)
        self.cfg = TrainConfig(
            pretrain_epochs=1, joint_epochs=1, finetune_epochs=0, n_init=2
        )
        self.model = train_dfcn(
            x,
            adj,
            2,
            config=self.cfg,
            seed=2,
            model_kwargs=dict(
                ae_hidden=(6,), graph_hidden=(5,), latent_dim=3, block_size=3
            ),
        ).model

    def test_unit_guidance_ignores_positive_row_and_center_scales(self):
        centers = self.x[:2]
        scaled = self.x * torch.arange(1, 13)[:, None]
        moved = centers * torch.tensor([[2.0], [0.25]])
        torch.testing.assert_close(
            soft_assignments(self.x, centers, unit_vectors=True),
            soft_assignments(scaled, moved, unit_vectors=True),
        )
        self.assertFalse(
            torch.allclose(
                soft_assignments(self.x, centers), soft_assignments(scaled, moved)
            )
        )

    def test_only_kl_changes_reduction(self):
        cfg = replace(self.cfg, finetune_epochs=1)

        def run(config):
            return fine_tune(deepcopy(self.model), self.x, self.adj, config, seed=2)

        baseline = run(cfg)
        averaged = run(replace(cfg, kl_reduction="batchmean"))
        self.assertEqual(baseline["reconstruction"], averaged["reconstruction"])
        self.assertGreater(baseline["kl"][0], 0)
        self.assertAlmostEqual(baseline["kl"][0] / len(self.x), averaged["kl"][0])
        with self.assertRaises(ValueError):
            replace(cfg, kl_reduction="mean")

    def test_no_guidance_leaves_centers_alone(self):
        cfg = replace(self.cfg, finetune_epochs=2, kl_weight=0)
        centers = self.model.centers.detach().clone()
        with patch("src.train.target_distribution") as target:
            _, grads, losses = diagnostics._trial(
                self.model, self.x, self.adj, cfg, 2, [0]
            )
        target.assert_not_called()
        torch.testing.assert_close(centers, self.model.centers)
        self.assertEqual(losses["reconstruction"], losses["finetune"])
        self.assertEqual(grads[0]["weighted_kl"], 0)

    def test_gradient_probes_preserve_minibatch_training(self):
        cfg = replace(self.cfg, finetune_epochs=3, batch_size=5)
        control = deepcopy(self.model)
        losses = fine_tune(control, self.x, self.adj, cfg, seed=2)
        snapshots, grads, measured = diagnostics._trial(
            self.model, self.x, self.adj, cfg, 2, [0, 1]
        )
        self.assertEqual(set(snapshots), {0, 1, 3})
        self.assertEqual(set(grads), {0, 1})
        self.assertGreater(grads[0]["weighted_kl"], 0)
        self.assertEqual(losses, measured)
        for actual, expected in zip(
            self.model.parameters(), control.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_paired_runs_reuse_checkpoint_and_validate_seed(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(diagnostics, "PROJECT", Path(directory)),
            patch.object(diagnostics, "load_dataset", return_value=self.graph),
            patch.object(diagnostics, "train_dfcn", wraps=train_dfcn) as train,
        ):
            root = Path(directory)
            records = list(
                diagnostics.run_diagnostics(
                    "dblp", 2, smoke=True, output=root, variants=["A", "H", "A"]
                )
            )
            train.assert_called_once()
            first, second = records
            self.assertEqual(first["checkpoint_sha256"], second["checkpoint_sha256"])
            self.assertEqual(first["scores"]["0"], second["scores"]["0"])
            self.assertEqual(set(first["scores"]), {"0", "1"})
            self.assertEqual(diagnostics.comparison_row(second)["variant"], "H")
            rows = list(csv.DictReader(diagnostics.summary_csv(records).splitlines()))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1]["rec_grad"], "")
            self.assertEqual(
                float(rows[-1]["l2_acc"]), second["scores"]["1"]["l2"]["acc"]
            )
            for record in records:
                path = root / "smoke/dblp/seed-2" / (record["variant"] + ".json")
                self.assertEqual(
                    json.loads(path.read_text()), json.loads(json.dumps(record))
                )
            path = root / "checkpoints" / first["checkpoint"]
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                diagnostics._initialization(self.graph, 3, "cpu", path, self.cfg)
