"""AE consistency objective and controlled J4 experiment."""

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
from torch.nn.functional import normalize

from scripts import diagnose_consistency as study
from src.losses import ae_consistency
from src.models import DFCN
from src.train import TrainConfig, _batches, fine_tune, graph_tensors


class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.features = np.random.default_rng(0).random((11, 5), dtype=np.float32)
        self.graph = sparse.diags([np.ones(10)] * 2, [-1, 1], format="csr")
        self.x, self.adj = graph_tensors(self.features, self.graph)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            self.model = DFCN(5, 2, ae_hidden=(8,), graph_hidden=(6,), latent_dim=3)
        self.config = TrainConfig(
            batch_size=4,
            finetune_epochs=3,
            target_interval=1,
            n_init=2,
            ae_consistency_weight=1.5,
            lr=0.01,
        )

    def test_distance_reductions_and_frozen_reference(self):
        z = torch.tensor([[3.0, 0.0], [0.0, 4.0], [-1.0, 0.0]], requires_grad=True)
        ref = torch.tensor([[1.0, 0.0]] * 3, requires_grad=True)
        loss = ae_consistency(z, ref)
        self.assertAlmostEqual(loss.item(), 3.0)
        self.assertAlmostEqual(ae_consistency(7 * z, ref, mean=True).item(), 1.0)
        loss.backward()
        self.assertIsNone(ref.grad)
        torch.testing.assert_close(z.grad[1], torch.tensor([-0.25, 0.0]))
        zeros = torch.zeros_like(z)
        self.assertEqual(ae_consistency(zeros, zeros).item(), 0.0)

    def test_minibatch_references_follow_ids_and_never_refresh(self):
        cfg = replace(self.config, kl_reduction="batchmean")
        with torch.no_grad():
            initial = normalize(self.model.ae.encoder(self.x), dim=1)
        with patch("src.train.ae_consistency", wraps=ae_consistency) as penalty:
            history = fine_tune(self.model, self.x, self.adj, cfg, seed=4)
        gen = torch.Generator().manual_seed(5)
        batches = [
            ids
            for _ in range(cfg.finetune_epochs)
            for ids, _, _ in _batches(self.x, self.adj, cfg.batch_size, gen)
        ]
        for call, ids in zip(penalty.call_args_list, batches, strict=True):
            self.assertFalse(call.args[1].requires_grad)
            self.assertTrue(call.kwargs["mean"])
            torch.testing.assert_close(call.args[1], initial[ids])
        self.assertGreater(history["ae_consistency"][-1], 0.0)
        np.testing.assert_allclose(
            history["finetune"],
            np.array(history["reconstruction"])
            + cfg.kl_weight * np.array(history["kl"])
            + cfg.ae_consistency_weight * np.array(history["ae_consistency"]),
            rtol=1e-6,
        )

    def test_disabled_loss_and_full_graph(self):
        for value in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                TrainConfig(ae_consistency_weight=value)
        baseline = deepcopy(self.model)
        cfg = replace(self.config, batch_size=None)
        with patch("src.train.ae_consistency") as penalty:
            previous = fine_tune(
                baseline,
                self.x,
                self.adj,
                replace(cfg, ae_consistency_weight=0),
                seed=0,
            )
        penalty.assert_not_called()
        self.assertNotIn("ae_consistency", previous)
        new = fine_tune(self.model, self.x, self.adj, cfg, seed=0)
        self.assertEqual(new["ae_consistency"][0], 0.0)
        self.assertEqual(previous["finetune"][0], new["finetune"][0])
        self.assertGreater(new["ae_consistency"][1], 0.0)
        self.assertFalse(
            torch.equal(self.model.ae.encoder[0].weight, baseline.ae.encoder[0].weight)
        )

    def test_paired_runner_and_replay_checks(self):
        graph = SimpleNamespace(
            features=self.features,
            adjacency=self.graph,
            spec=SimpleNamespace(classes=2),
            labels=np.arange(11) % 2,
        )
        meta = dict(
            dataset="dblp", seed=4, dataset_sha256="data", checkpoint_sha256="model"
        )
        init = (graph, TrainConfig(n_init=2), None, meta)
        with (
            TemporaryDirectory() as folder,
            patch.object(study, "EPOCHS", 2),
            patch.object(study, "prepare_diagnostics", return_value=init),
            patch.object(
                study, "load_pretrained", side_effect=lambda _: deepcopy(self.model)
            ),
        ):
            trial = study.run_pair("dblp", 4, Path(folder))
            rows = list(study.paired_rows(trial))
            self.assertEqual(len(rows), 2)
            summary = list(study.summarize(rows, [4]))
            self.assertEqual(len(summary), 4)
            self.assertEqual(
                summary[1]["acc_gain_pp"],
                round(100 * (rows[1]["raw_acc"] - rows[0]["raw_acc"]), 2),
            )
            with self.assertRaisesRegex(ValueError, "Seed mismatch"):
                list(study.summarize(rows, [4, 5]))
            with self.assertRaisesRegex(ValueError, "checkpoints"):
                list(
                    study.summarize(
                        [rows[0], dict(rows[1], checkpoint_sha256="changed")], [4]
                    )
                )
            corrupt = deepcopy(trial)
            corrupt["results"]["J4"]["losses"]["finetune"][0] += 1
            with self.assertRaisesRegex(ValueError, "objective"):
                list(study.paired_rows(corrupt))
            trial["results"]["J4_consistency"]["config"]["lr"] = 0.1
            with self.assertRaisesRegex(ValueError, "Only the AE"):
                list(study.paired_rows(trial))
