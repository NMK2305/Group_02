"""Check matching, gradient arithmetic and paired endpoint summaries."""

import json
import unittest
from dataclasses import asdict, replace

from scripts.analyze_dcrn_gamma import TERMS, summarize, validate
from src.data import DATASETS
from src.metrics import METRICS
from src.train import revised_dblp
from src.train_dcrn import DCRNConfig


def record(gamma, seed=3, dataset="dblp"):
    spec = DATASETS[dataset]
    base, options = revised_dblp(spec.nodes)
    cfg = DCRNConfig(gamma=gamma, lr=1e-4 if dataset == "dblp" else 5e-5)
    history = {term: [1.0] * cfg.epochs for term in TERMS}
    history["total"] = [13 + gamma] * cfg.epochs
    return dict(
        seed=seed,
        gamma=gamma,
        epoch=cfg.epochs,
        variant=cfg.variant,
        dataset=dataset,
        dataset_sha256=spec.sha256,
        config=asdict(cfg),
        smoke=False,
        pretraining=asdict(replace(base, normalization="symmetric", finetune_epochs=0)),
        architecture=dict(
            **json.loads(json.dumps(options)),
            input_dim=50 if dataset == "dblp" else spec.features,
            n_clusters=spec.classes,
            latent_dim=20,
        ),
        preprocessing="pca50-full" if dataset == "dblp" else "raw",
        fusion="node",
        readout_k=spec.classes,
        source_sha256="code",
        torch_version="test",
        device="cpu",
        checkpoint_sha256=f"seed-{seed}",
        scores=dict.fromkeys(METRICS, 0.5),
        losses=history,
        gradients=[],
    )


class GammaTest(unittest.TestCase):
    def test_paired_means_and_direction(self):
        records = [record(g, s, "acm") for g in (0, 1000) for s in (0, 1)]
        records[0]["scores"]["acc"] = 0.60
        records[1]["scores"]["acc"] = 0.48
        runs = validate(records, "acm", (0, 1), (0, 1000))
        first = next(summarize(runs, (0, 1), (0, 1000)))
        self.assertEqual(first["wins"], 1)
        self.assertAlmostEqual(first["change_vs_1000_pp"], 4)
        self.assertAlmostEqual(first["change_std_pp"], 6)

    def test_invalid_pair(self):
        a, b = record(0), record(1000)
        for records in (
            [a],
            [a, a, b],
            [a, dict(b, epoch=1)],
            [a, dict(b, smoke=True)],
            [a, dict(b, checkpoint_sha256="other")],
            [a, dict(b, source_sha256="old")],
        ):
            with self.assertRaises(ValueError):
                validate(records, "dblp", (3,), (0, 1000))
        b["losses"]["feature"][0] = 2
        b["losses"]["total"][0] += 1
        with self.assertRaisesRegex(ValueError, "initialization"):
            validate([a, b], "dblp", (3,), (0, 1000))

    def test_invalid_gradient_or_loss(self):
        r = record(1)
        g = dict(
            epoch=1,
            other_norm=2,
            total_norm=1,
            propagation_ratio=0.5,
            propagation_cosine=-1,
        )
        for k in TERMS:
            g[f"raw_{k}"] = 1
            g[f"weighted_{k}"] = 10 if k == "kl" else 1
        r["gradients"] = [g]
        validate([r], "dblp", (3,), (1,), (1,))
        for field in ("total_norm", "weighted_kl", "propagation_ratio", "epoch"):
            r["gradients"] = [dict(g, **{field: 99})]
            with self.assertRaises(ValueError):
                validate([r], "dblp", (3,), (1,), (1,))
        r["losses"]["total"][-1] = 0
        with self.assertRaisesRegex(ValueError, "weighted loss"):
            validate([r], "dblp", (3,), (1,), (1,))
