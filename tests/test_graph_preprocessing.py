"""Graph PCA, stage scoring and matched preprocessing comparisons."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize

from scripts import diagnose_preprocessing as study
from src.data import DATASETS, GraphDataset, graph_pca_features
from src.train import load_pretrained


class GraphInputTests(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(7).random((31, 24), dtype=np.float32)
        x[0] = 0
        self.x = sparse.csr_matrix(x)
        self.a = sparse.diags([np.ones(30)] * 2, [-1, 1], format="csr")
        self.a[-1, -2] = self.a[-2, -1] = 0

    def test_walk_before_projection_including_zero_hop_control(self):
        features = self.x.toarray()
        adj = self.a.toarray()
        p = adj + np.eye(len(adj))
        p /= p.sum(1, keepdims=True)
        for hops in (0, 2):
            z = graph_pca_features(self.x, self.a, hops=hops, n_components=4, seed=5)
            x = np.linalg.matrix_power(p, hops) @ normalize(features)
            u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
            expected = normalize(u[:, :4] * s[:4])
            np.testing.assert_allclose(z @ z.T, expected @ expected.T, atol=2e-5)
            self.assertEqual(z.shape, (31, 4))
        np.testing.assert_array_equal(self.x.toarray(), features)
        np.testing.assert_array_equal(self.a.toarray(), adj)

    def test_invalid_inputs(self):
        for hops in (-1, 0.5):
            with self.assertRaisesRegex(ValueError, "hops"):
                graph_pca_features(self.x, self.a, hops=hops)
        with self.assertRaisesRegex(ValueError, "Adjacency"):
            graph_pca_features(self.x[:-1], self.a)
        with self.assertRaisesRegex(ValueError, "n_components"):
            graph_pca_features(self.x, self.a, n_components=24)

    def test_short_fit_uses_new_input_at_every_stage(self):
        spec = replace(DATASETS["dblp"], nodes=31, features=24, classes=2)
        graph = GraphDataset(spec, self.x, self.a, np.arange(31) % 2)
        config = replace(
            study.schedule("dblp"),
            pretrain_epochs=1,
            joint_epochs=1,
            finetune_epochs=2,
            n_init=2,
            batch_size=8,
        )
        rows = []
        with (
            TemporaryDirectory() as directory,
            patch.object(study, "load_dataset", return_value=graph),
            patch.object(study, "schedule", return_value=config),
            patch.dict(study.DATASETS, dblp=spec),
            patch.object(torch, "get_num_threads", return_value=1),
        ):
            for variant in study.HOPS:
                record = study.run_trial("dblp", 3, variant, Path(directory))
                path = Path(directory) / "dblp" / "seed-3" / f"{variant}.pt"
                self.assertEqual(study._digest(path), record["checkpoint_sha256"])
                model = load_pretrained(path)
                self.assertEqual(
                    model.architecture["input_dim"], 24 if variant == "smooth" else 20
                )
                group = list(study.observations(record, "dblp", 3, variant))
                self.assertEqual(
                    [(r["stage"], r["readout"]) for r in group],
                    [
                        ("input", "raw"),
                        ("joint", "raw"),
                        ("joint", "l2"),
                        ("final", "raw"),
                        ("final", "l2"),
                    ],
                )
                rows.extend(group)
                record["hops"] += 1
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    list(study.observations(record, "dblp", 3, variant))
        summary = list(study.summarize(rows, [3]))
        self.assertEqual(
            summary[5]["acc_gain_vs_pca_pp"],
            round(100 * (rows[5]["acc"] - rows[0]["acc"]), 2),
        )
        with self.assertRaisesRegex(ValueError, "Seed mismatch"):
            list(study.summarize(rows, [3, 4]))

    def test_matching_with_saved_raw_input_control(self):
        saved = [
            dict(
                dataset="dblp",
                dataset_sha256=DATASETS["dblp"].sha256,
                seed=seed,
                checkpoint_sha256=str(seed),
                variant=variant,
                epoch=100,
                ae_consistency_weight=weight,
                **{
                    f"{kind}_{m}": 0.4 + seed * 0.1
                    for kind in ("raw", "l2")
                    for m in study.METRICS
                },
            )
            for seed in (0, 1)
            for variant, weight in (("J4", 0), ("J4_consistency", 1))
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "controls.csv"
            path.write_text(study.csv_text(saved))
            controls = list(study.controls("dblp", [0, 1], path))
            saved[0]["epoch"] = 200
            path.write_text(study.csv_text(saved))
            with self.assertRaisesRegex(ValueError, "control"):
                list(study.controls("dblp", [0, 1], path))
        self.assertEqual(len(controls), 4)
        variants = [
            dict(row, variant="pca", acc=row["acc"] + 0.01)
            for row in reversed(controls)
        ]
        summary = list(study.summarize(controls + variants, [0, 1]))
        for result in summary[2:]:
            self.assertEqual(result["acc_wins_vs_j4"], 2)
            self.assertEqual(result["acc_gain_vs_j4_pp"], 1.0)
