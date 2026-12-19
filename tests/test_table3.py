"""Validate independent baselines without downloading data or starting W&B."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from baselines.models import soft, target
from baselines.train import ALL, READOUTS, Trial, diffusion, pairs, plan, sparse_tensor
from src.data import normalize_adjacency
from threadpoolctl import threadpool_limits


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.threads = threadpool_limits(limits=1)
        self.addCleanup(self.threads.restore_original_limits)
        self.x = torch.randn((18, 9), generator=torch.Generator().manual_seed(7))
        self.a = sp.diags([1.0, 1.0], [-1, 1], shape=(18, 18), format="csr")
        self.s = sparse_tensor(normalize_adjacency(self.a, "symmetric"), "cpu")

    def trial(self, name, ae=None, epochs=None):
        cfg = plan(name, "dblp", True)
        if epochs:
            cfg["epochs"] = epochs
        return Trial(
            name,
            self.x,
            self.a,
            3,
            dict(seed=0, config=cfg),
            self.path / (name + ".pt"),
            ae,
            diffusion(self.s, "cpu") if name == "MVGRL" else None,
        )

    def test_readouts(self):
        weights = None
        readouts = set()
        for name in ALL:
            with self.subTest(name=name):
                t = self.trial(name, weights)
                before = {k: v.detach().clone() for k, v in t.net.named_parameters()}
                t.train()
                for k, p in t.net.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all(), k)
                for module in t.net:
                    if name == "DEC" and module == "centers":
                        continue
                    self.assertTrue(
                        any(
                            not torch.equal(before[k], p)
                            for k, p in t.net.named_parameters()
                            if k.startswith(module + ".")
                        ),
                        module,
                    )
                for key, (z, ids) in t.results().items():
                    self.assertEqual(len(z), len(self.x))
                    self.assertEqual(ids.shape, (len(self.x),))
                    self.assertTrue(np.isfinite(z).all())
                    self.assertTrue(((ids >= 0) & (ids < 3)).all())
                    readouts.add(key)
                if name == "AE":
                    weights = t.net["ae"].state_dict()
        self.assertEqual(readouts, set(READOUTS))

    def test_resume(self):
        for name in ("AE", "ARVGA", "DAEGC", "MVGRL"):
            with self.subTest(name=name):
                ref = self.trial(name, epochs=3)
                ref.train()
                ref.path.unlink()
                self.trial(name, epochs=3).train(stop=1)
                replay = self.trial(name, epochs=3)
                replay.train()
                self.assertEqual(ref.history, replay.history)
                for k, w in ref.net.state_dict().items():
                    self.assertTrue(torch.equal(w, replay.net.state_dict()[k]), k)
                with self.assertRaises(ValueError):
                    self.trial(name, epochs=4).restore()

    def test_graph(self):
        a = self.s.to_dense()
        neg = pairs(self.s.indices(), len(a), 0)
        self.assertFalse(torch.any(a[neg[0], neg[1]]))
        expected = 0.2 * torch.linalg.inv(torch.eye(len(a)) - 0.8 * a)
        torch.testing.assert_close(diffusion(self.s, "cpu"), expected)

    def test_target(self):
        z = self.x.requires_grad_()
        q = soft(z, z[:3])
        p = target(q)
        self.assertFalse(p.requires_grad)
        for v in (p, q):
            torch.testing.assert_close(v.sum(1), torch.ones(len(z)))


if __name__ == "__main__":
    unittest.main()
