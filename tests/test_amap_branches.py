"""Verify readout shortcuts, pretraining replay and matched branch summaries."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse

from scripts import diagnose_amap_branches as study
from src.models import DFCN
from src.train import TrainConfig, graph_tensors


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.graph = SimpleNamespace(
            spec=SimpleNamespace(classes=2, sha256="test"),
            features=sparse.csr_matrix(
                np.random.default_rng(12).normal(size=(24, 22)).astype(np.float32)
            ),
            adjacency=sparse.diags([np.ones(23)] * 2, [-1, 1], format="csr"),
            labels=np.arange(24) % 2,
        )
        self.config = TrainConfig(
            pretrain_epochs=1,
            joint_epochs=2,
            finetune_epochs=0,
            batch_size=7,
            n_init=2,
            unit_init=True,
            lr=0.001,
        )

    def test_early_outputs_match_fusion_equations_and_skip_attention(self):
        x, adj = graph_tensors(self.graph.features, self.graph.adjacency)
        model = DFCN(x.size(1), 2, block_size=8).eval()
        with torch.no_grad():
            model.fusion.alpha.fill_(0.41)
            model.fusion.beta.fill_(-0.2)
            full = model.encode(x, adj)
            blend = 0.41 * full.z_ae + 0.59 * full.z_igae
            local = adj.to_dense() @ blend
            expected = local - 0.2 * ((local @ local.T).softmax(1) @ local)
            torch.testing.assert_close(full.z, expected)
            vectors = study.capture(model, x, adj, "joint")["vectors"]
            with patch("src.models.fusion._attend", side_effect=AssertionError):
                for name, values in [("mixed", blend), ("local", local)]:
                    early = model.encode(x, adj, fusion_stage=name)
                    torch.testing.assert_close(early.z, values)
                    torch.testing.assert_close(early.z, vectors[name])
                    torch.testing.assert_close(early.z_igae, full.z_igae)
                with self.assertRaisesRegex(ValueError, "stage"):
                    model.encode(x, adj, fusion_stage="missing")

    def test_replay_matches_fresh_snapshots_and_rejects_changed_losses(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "load_dataset", return_value=self.graph),
            patch.object(
                study.inputs,
                "schedule",
                return_value=replace(self.config, finetune_epochs=1),
            ),
        ):
            record = study.fresh_trial(7, Path(tmp))
            checkpoint = Path(tmp) / "seed-7" / "graph_pca.pt"
            features = study.graph_pca_features(
                self.graph.features, self.graph.adjacency, seed=7
            )
            expected = dict(record, joint=record["stages"]["joint"]["fused"])
            replay = study.trace(
                self.graph, features, self.config, 7, checkpoint, expected
            )
            self.assertEqual(replay, record["stages"])
            expected["losses"]["ae"][0] += 1
            with self.assertRaisesRegex(ValueError, "Independent ae"):
                study.trace(self.graph, features, self.config, 7, checkpoint, expected)
        rows = list(study.observations(record))
        self.assertEqual(len(rows), 28)
        summary = list(study.summarize(rows, [7]))
        self.assertEqual(len(summary), 28)
        self.assertEqual(
            record["stages"]["independent"]["local"],
            record["stages"]["independent"]["fused"],
        )
        with self.assertRaisesRegex(ValueError, "Seed mismatch"):
            list(study.summarize(rows, [7, 8]))
        rows[-1]["checkpoint_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "checkpoints"):
            list(study.summarize(rows, [7]))
