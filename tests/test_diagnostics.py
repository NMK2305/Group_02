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

    def test_refresh_schedule_and_frozen_target(self):
        cfg = replace(self.cfg, batch_size=5, finetune_epochs=6, unit_init=True)
        for interval, expected in ((1, list(range(6))), (2, [0, 2, 4]), (None, [0])):
            builds, stats = [], {}
            diagnostics._trial(
                deepcopy(self.model),
                self.x,
                self.adj,
                replace(cfg, target_interval=interval),
                2,
                range(6),
                center_stats=stats,
                refresh_epochs=builds,
            )
            self.assertEqual(builds, expected)
            for epoch, snapshot in stats.items():
                active = max(t for t in expected if t <= epoch)
                self.assertEqual(snapshot["active_epoch"], active)
                np.testing.assert_array_equal(
                    snapshot["active_ids"], stats[active]["target_ids"]
                )
                self.assertEqual(
                    snapshot["active_confidence"], stats[active]["target_confidence"]
                )
                if epoch in builds:
                    self.assertEqual(snapshot["target_disagreement"], 0)

    def test_midpoint_matches_a_shorter_fit_at_a_refresh_boundary(self):
        def run(epochs):
            config = replace(
                self.cfg,
                batch_size=5,
                unit_init=True,
                target_interval=2,
                finetune_epochs=epochs,
            )
            return diagnostics._trial(
                deepcopy(self.model),
                self.x,
                self.adj,
                config,
                2,
                [0, 2],
                center_stats={},
                refresh_epochs=[],
            )

        short, _, history = run(2)
        full, _, longer = run(4)
        np.testing.assert_array_equal(short[2], full[2])
        for key in history:
            self.assertEqual(history[key], longer[key][:2])

    def test_acm_fixed_endpoints_and_paper_errors(self):
        def trial(code):
            settings = diagnostics.study_variants(refresh_study=True)[code]
            builds = list(range(0, 200, settings["target_interval"]))
            scores = {}
            for epoch, value in [(100, 0.909), (200, 0.8181)]:
                metrics = dict(acc=value, nmi=0.694, ari=0.749, macro_f1=0.908)
                scores[str(epoch)] = dict(
                    raw=metrics,
                    l2=metrics,
                    active_epoch=max(e for e in builds if e <= epoch),
                )
            return dict(
                dataset="acm",
                dataset_sha256="graph",
                architecture={},
                seed=0,
                study="refresh",
                mode="pilot",
                device="cpu",
                torch_threads=1,
                config=dict(finetune_epochs=200, **settings),
                variant=code,
                checkpoint_sha256="same",
                scores=scores,
                refresh_epochs=builds,
            )

        j1, j4 = trial("J1"), trial("J4")
        rows = diagnostics.acm_summary([j4, j1])
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            [
                (r["variant"], r["epoch"], r["target_builds"])
                for r in rows
                if r["readout"] == "raw"
            ],
            [("J1", 200, 200), ("J4", 200, 8), ("J4", 100, 4)],
        )
        self.assertEqual(rows[2]["acc_relative_error_pct"], 10)
        self.assertEqual(rows[2]["acc_gap_pp"], -9.09)
        self.assertEqual(rows[4]["acc_relative_error_pct"], 0)
        self.assertEqual(rows[4]["macro_f1_paper_pct"], 90.8)
        for invalid in (
            [j1],
            [j4],
            [j1, j1, j4],
            [j1, dict(j4, mode="smoke")],
            [j1, dict(j4, checkpoint_sha256="other")],
            [j1, dict(j4, refresh_epochs=[0])],
            [j1, dict(j4, scores={"200": j4["scores"]["200"]})],
        ):
            with self.assertRaises(ValueError):
                diagnostics.acm_summary(invalid)

    def test_refresh_study_summary_and_logging(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(diagnostics, "PROJECT", Path(directory)),
            patch.object(diagnostics, "load_dataset", return_value=self.graph),
        ):
            records = list(
                diagnostics.run_diagnostics(
                    "dblp", 2, smoke=True, output=directory, refresh_study=True
                )
            )
            self.assertEqual(len(records), 5)
            self.assertEqual(len(diagnostics.refresh_summary(records)), 10)
            self.assertEqual(
                diagnostics.refresh_summary(records)[-1]["target_interval"], "frozen"
            )
            original = next(
                diagnostics.run_diagnostics(
                    "dblp",
                    2,
                    smoke=True,
                    output=directory,
                    center_study=True,
                    variants=["J"],
                )
            )
            for r in records:
                self.assertEqual(r["losses"], original["losses"])
                self.assertEqual(r["checkpoint_sha256"], original["checkpoint_sha256"])
                self.assertEqual(r["refresh_epochs"], [0])
                self.assertEqual(
                    r["scores"]["1"]["active_acc"], r["scores"]["0"]["target_acc"]
                )
                self.assertNotIn("active_ids", r["scores"]["1"])
                self.assertTrue(
                    (
                        Path(directory)
                        / "refresh/smoke/dblp/seed-2"
                        / (r["variant"] + ".json")
                    ).exists()
                )
            with self.assertRaises(ValueError):
                diagnostics.refresh_summary(records[:-1])
            with self.assertRaisesRegex(ValueError, "construction"):
                diagnostics.refresh_summary(
                    [*records[:-1], dict(records[-1], refresh_epochs=[0, 1])]
                )
            with self.assertRaisesRegex(ValueError, "only one study"):
                diagnostics.study_variants(center_study=True, refresh_study=True)
            rows = list(csv.DictReader(diagnostics.summary_csv(records).splitlines()))
            self.assertEqual(rows[-1]["target_interval"], "frozen")
            self.assertEqual(rows[-1]["active_epoch"], "0")
            with patch("wandb.init") as init:
                diagnostics.log_diagnostic(records[-1])
                self.assertEqual(init.call_args.kwargs["group"], "dfcn-refresh")
                calls = init.return_value.__enter__.return_value.log.call_args_list
                self.assertEqual(
                    [c.args[0]["refresh/target_built"] for c in calls], [1, 0]
                )
                self.assertIn("refresh/active_acc", calls[-1].args[0])
