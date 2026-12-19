"""Stage boundaries, graph controls, and DFCN diagnostic records."""

import csv
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from src import pretrain_diagnostics as stages
from src.losses import reconstruction_loss
from src.models import DFCN
from src.train import TrainConfig, load_pretrained, train_dfcn


class PretrainDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(1).normal(size=(12, 4)).astype(np.float32)
        self.adj = sparse.diags([np.ones(11)] * 2, [-1, 1], format="csr")
        self.config = TrainConfig(
            pretrain_epochs=2, joint_epochs=2, finetune_epochs=2, n_init=2, batch_size=6
        )

    def fit(self, config, **kwargs):
        return train_dfcn(self.x, self.adj, 2, config=config, seed=0, **kwargs)

    def test_observation_does_not_change_training(self):
        control = self.fit(self.config)
        snapshots = {}

        def capture(stage, model, x, adj):
            self.assertFalse(torch.is_grad_enabled())
            snapshots[stage] = stages._capture(model, x, adj, stage)

        observed = self.fit(self.config, stage_observer=capture)
        self.assertEqual(list(snapshots), ["independent", "joint", "finetune"])
        self.assertIsNone(snapshots["independent"]["centers"])
        self.assertEqual(observed.loss_history, control.loss_history)
        np.testing.assert_array_equal(
            control.embedding, snapshots["finetune"]["vectors"]["fused"].numpy()
        )
        self.assertFalse(
            torch.equal(snapshots["joint"]["centers"], observed.model.centers)
        )

    def test_adjacency_overrides_end_at_stage_boundary(self):
        config = replace(
            self.config, independent_adjacency_weight=0, joint_adjacency_weight=0
        )
        control = self.fit(self.config)
        with patch("src.train.reconstruction_loss", wraps=reconstruction_loss) as rec:
            run = self.fit(config)
        self.assertEqual(
            [call.kwargs["adjacency_weight"] for call in rec.call_args_list],
            [0] * 4 + [0.1] * 4,
        )
        self.assertEqual(run.loss_history["ae"], control.loss_history["ae"])
        self.assertLess(run.loss_history["igae"][0], control.loss_history["igae"][0])
        for key in ("independent_adjacency_weight", "joint_adjacency_weight"):
            with self.assertRaises(ValueError):
                replace(config, **{key: float("nan")})

    def test_graph_activation_and_checkpoint(self):
        with self.assertRaises(ValueError):
            DFCN(4, 2, graph_activation="invalid")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            run = self.fit(
                replace(self.config, finetune_epochs=0),
                model_kwargs={"graph_activation": "tanh"},
                pretrained_path=path,
            )
            model = load_pretrained(path)
        self.assertIsInstance(model.igae.encoder.activation, torch.nn.Tanh)
        self.assertIsInstance(model.igae.decoder.activation, torch.nn.Tanh)
        x = torch.from_numpy(self.x)
        adj = torch.eye(len(x))
        first, second, third = model.igae.encoder.layers
        expected = third(second(first(x, adj).tanh(), adj).tanh(), adj)
        torch.testing.assert_close(expected, run.model.igae.encoder(x, adj))

    def test_trial_variants_save_full_scores_and_keep_kl(self):
        graph = SimpleNamespace(
            features=sparse.csr_matrix(self.x),
            adjacency=self.adj,
            labels=np.arange(len(self.x)) % 2,
            spec=SimpleNamespace(classes=2, sha256="fixture"),
        )
        with (
            TemporaryDirectory() as directory,
            patch.object(stages, "load_dataset", return_value=graph),
        ):
            trials = []
            for v in stages.VARIANTS:
                r = stages.run_stage_trial(
                    "dblp",
                    v,
                    1,
                    smoke=True,
                    offline=True,
                    finetune=True,
                    output=directory,
                )
                path = Path(directory) / f"stages/smoke/dblp/seed-1/{v}-full.json"
                self.assertEqual(
                    json.loads(path.read_text()), json.loads(json.dumps(r))
                )
                self.assertEqual(r["config"]["kl_weight"], 10)
                self.assertEqual(len(r["losses"]["kl"]), 1)
                for s in r["stages"].values():
                    self.assertEqual(sum(s["igae"]["counts"]), len(self.x))
                    self.assertEqual(
                        set(s["fused"]["raw"]), {"acc", "nmi", "ari", "macro_f1"}
                    )
                trials.append(r)
            rows = list(csv.DictReader(stages.stage_csv(trials).splitlines()))
            self.assertEqual(len(rows), 3 * len(trials))
            self.assertTrue(
                all(0 < float(row["igae_largest_share"]) <= 1 for row in rows)
            )

    def test_pretrain_only_logs_two_phases_and_preserves_input(self):
        features = sparse.csr_matrix(self.x)
        graph = SimpleNamespace(
            features=features,
            adjacency=self.adj,
            labels=np.arange(12) % 2,
            spec=SimpleNamespace(classes=2, sha256="fixture"),
        )
        with (
            TemporaryDirectory() as directory,
            patch.object(stages, "load_dataset", return_value=graph),
            patch.object(stages, "train_dfcn", wraps=train_dfcn) as train,
            patch("wandb.init") as init,
        ):
            trial = stages.run_stage_trial(
                "dblp", "l2", 0, smoke=True, output=directory
            )
            np.testing.assert_array_equal(features.toarray(), self.x)
            normalized = train.call_args.args[0].toarray()
            np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1, atol=1e-6)
            self.assertEqual(list(trial["stages"]), ["independent", "joint"])
            self.assertEqual(trial["losses"]["kl"], [])
            stages.log_stage_trial(trial)
            self.assertEqual(init.call_args.kwargs["mode"], "offline")
            calls = init.return_value.__enter__.return_value.log.call_args_list
            self.assertEqual(len(calls), 2)
            self.assertIn("independent/igae_largest_share", calls[0].args[0])
            self.assertIn("joint/fused_raw_acc", calls[1].args[0])
