"""Verify matched comparisons, score isolation and fusion calibration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from scripts import amap_gap as gap
from src.models import DFCN


class AmapTests(unittest.TestCase):
    def test_matching(self):
        for name, values in gap.ARMS.items():
            ref = values[-1]
            if ref:
                with self.subTest(name=name):
                    self.assertEqual(
                        sum(a != b for a, b in zip(values[:-1], gap.ARMS[ref][:-1])), 1
                    )
        self.assertEqual(gap.ARMS["published_weights"][-1], "pca_row_normalization")

    def test_calibration_is_fixed(self):
        model = DFCN(5, 3, node_count=12)
        x = torch.randn(12, 5)
        a = torch.eye(12)
        initial = model.encode(x, a)
        scale = gap.calibrate(model, x, a)
        after = model.encode(x, a)
        torch.testing.assert_close(initial.z_ae, after.z_ae)
        torch.testing.assert_close(initial.z_igae, after.z_igae)
        torch.testing.assert_close(
            after.z, 0.5 * (initial.z_ae + scale * initial.z_igae)
        )
        self.assertAlmostEqual(
            float(initial.z_ae.detach().norm(dim=1).mean()),
            scale * float(initial.z_igae.detach().norm(dim=1).mean()),
            places=5,
        )
        after.z.square().sum().backward()
        self.assertTrue(torch.isfinite(model.fusion.graph_weight.grad).all())

    def test_resume(self):
        x = np.random.default_rng(42).normal(size=(108, 110)).astype("float32")
        a = sparse.diags([1.0, 1.0], [-1, 1], shape=(108, 108), format="csr")
        g = SimpleNamespace(
            spec=SimpleNamespace(classes=8, sha256="test"),
            labels=np.arange(108) % 8,
            adjacency=a,
        )
        with TemporaryDirectory() as td, threadpool_limits(limits=1):
            root = Path(td)
            weights = root / "weights"
            weights.write_bytes(b"test")

            def dummy(path, n, device):
                return DFCN(100, 8, **gap.revised_dblp(n)[1])

            with (
                patch.object(gap, "WEIGHT_SHA", gap.sha(weights)),
                patch.object(gap, "author_model", dummy),
            ):
                params = (g, x, weights, root, [0], "cpu", True)
                results = gap.study(*params)
                self.assertEqual(len(results), 7)
                self.assertEqual(len(gap.summarize(results)), 56)
                with patch.object(gap, "train_dcrn", side_effect=AssertionError):
                    self.assertEqual(gap.study(*params), results)
                self.assertFalse((root / "formal").exists())
                (root / "smoke/0/pca.npz").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "corrupted"):
                    gap.study(*params)
