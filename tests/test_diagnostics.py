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

    def test_center_initialization_is_independent_of_guidance(self):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import normalize
        from src.train import initialize_centers

        with torch.no_grad():
            z = self.model.encode(self.x, self.adj).z.numpy()
        for init in (True, False):
            expected = (
                KMeans(n_clusters=2, n_init=self.cfg.n_init, random_state=2)
                .fit(normalize(z) if init else z)
                .cluster_centers_
            )
            for guidance in (True, False):
                config = replace(self.cfg, unit_init=init, unit_guidance=guidance)
                initialize_centers(self.model, self.x, self.adj, config, seed=2)
                np.testing.assert_allclose(
                    self.model.centers.detach().numpy(), expected
                )
        self.assertTrue(replace(self.cfg, unit_guidance=True).normalize_initialization)
        self.assertFalse(self.cfg.normalize_initialization)

    def test_center_study_reuses_weights_and_logs_after_training(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(diagnostics, "PROJECT", Path(directory)),
            patch.object(diagnostics, "load_dataset", return_value=self.graph),
            patch.object(diagnostics, "train_dfcn", wraps=train_dfcn) as train,
        ):
            root = Path(directory)
            records = list(
                diagnostics.run_diagnostics(
                    "dblp", 2, smoke=True, output=root, center_study=True
                )
            )
            train.assert_called_once()
            self.assertEqual([t["variant"] for t in records], ["A", "J", "K", "C"])
            self.assertEqual(len({t["checkpoint_sha256"] for t in records}), 1)
            for trial in records:
                self.assertEqual(
                    trial["scores"]["0"]["raw"], records[0]["scores"]["0"]["raw"]
                )
                self.assertTrue(
                    (
                        root
                        / "centers/smoke/dblp/seed-2"
                        / (trial["variant"] + ".json")
                    ).exists()
                )
                for scores in trial["scores"].values():
                    self.assertNotIn("target_ids", scores)
                    self.assertTrue(0 <= scores["target_acc"] <= 1)
                    self.assertTrue(0.5 <= scores["igae_largest_share"] <= 1)
            self.assertEqual(len(diagnostics.center_summary(records)), 8)
            with self.assertRaises(ValueError):
                diagnostics.center_summary(records[:-1])
            with self.assertRaisesRegex(ValueError, "checkpoints"):
                diagnostics.center_summary(
                    [*records[:-1], dict(records[-1], checkpoint_sha256="wrong")]
                )
            with self.assertRaisesRegex(ValueError, "settings"):
                diagnostics.center_summary(
                    [*records[:-1], dict(records[-1], config=records[0]["config"])]
                )
            with patch("wandb.init") as init:
                run = init.return_value.__enter__.return_value
                run.id = "test-run"
                records[1]["wandb_id"] = diagnostics.log_diagnostic(records[1])
                self.assertEqual(init.call_args.kwargs["group"], "dfcn-centers")
                self.assertEqual(init.call_args.kwargs["mode"], "offline")
                self.assertIn("centers/target_acc", run.log.call_args.args[0])
            rows = list(csv.DictReader(diagnostics.summary_csv(records).splitlines()))
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows[2]["wandb_id"], "test-run")
            self.assertEqual(rows[2]["unit_init"], "True")
            self.assertEqual(rows[2]["unit_guidance"], "False")

    def test_center_study_controls_reproduce_existing_variants(self):
        for code in ("A", "C"):
            legacy = replace(
                self.cfg, finetune_epochs=2, **diagnostics.PLAN["variants"][code]
            )
            config = replace(
                self.cfg, finetune_epochs=2, **diagnostics.PLAN["center_variants"][code]
            )
            original = diagnostics._trial(
                deepcopy(self.model), self.x, self.adj, legacy, 2, [0]
            )
            observed = diagnostics._trial(
                deepcopy(self.model), self.x, self.adj, config, 2, [0], center_stats={}
            )
            np.testing.assert_array_equal(original[0][2], observed[0][2])
            self.assertEqual(original[1:], observed[1:])
