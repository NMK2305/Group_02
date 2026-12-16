"""Check the matched DBLP ablation and attribution across all loss orders."""

import unittest
from dataclasses import asdict

from scripts.analyze_dcrn_ablation import comparisons, decompose, validate
from src.data import DATASETS
from src.metrics import METRICS
from src.train_dcrn import DCRNConfig, VARIANTS


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for name, terms in VARIANTS.items():
            cfg = DCRNConfig(variant=name)
            losses = {k: [0.1] * 400 for k in ("reconstruction", "kl", *terms)}
            loss = 1.1 + sum(100 if k == "propagation" else 0.1 for k in terms)
            self.records.append(
                dict(
                    variant=name,
                    config=asdict(cfg),
                    epoch=400,
                    seed=3,
                    smoke=False,
                    dataset="dblp",
                    dataset_sha256=DATASETS["dblp"].sha256,
                    preprocessing="pca50-full",
                    fusion="node",
                    checkpoint_sha256="abc",
                    device="cpu",
                    architecture={},
                    torch_version="test",
                    pretraining={},
                    scores=dict.fromkeys(METRICS, 0.5),
                    losses=dict(losses, total=[loss] * 400),
                )
            )

    def test_missing_duplicate_or_mismatched_trials_cannot_be_compared(self):
        self.assertEqual(len(validate(self.records, 3)), 10)
        for trials in (self.records[1:], [*self.records, self.records[0]]):
            with self.assertRaises(ValueError):
                validate(trials, 3)
        for changes in (
            dict(checkpoint_sha256="other"),
            dict(epoch=40),
            dict(seed=1),
            dict(smoke=True),
        ):
            with self.assertRaises(ValueError):
                validate([*self.records[:-1], dict(self.records[-1], **changes)], 3)

    def test_initial_condition_and_later_loss_checks(self):
        record = self.records[-1]
        record["losses"]["kl"][0] += 0.01
        record["losses"]["total"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "Unmatched initial"):
            validate(self.records, 3)
        record["losses"]["kl"][0] = 0.1
        record["losses"]["total"][0] -= 0.1
        record["losses"]["total"][-1] += 0.2
        with self.assertRaisesRegex(ValueError, "epoch 400"):
            validate(self.records, 3)

    def test_all_twelve_two_view_contrasts_and_interaction_split(self):
        # Sample alone costs 4 points. Feature alone gains 1. A 6-point
        # interaction between them should be split evenly, regardless of P.
        scores = {}
        for name, terms in VARIANTS.items():
            s, f = "sample" in terms, "feature" in terms
            scores[name] = dict.fromkeys(
                METRICS, 0.6 - 0.04 * s + 0.01 * f + 0.06 * s * f
            )
        scores["Baseline"] = dict.fromkeys(METRICS, 0.62)
        rows = list(comparisons(scores))
        self.assertEqual(len(rows), 14)
        for row in rows[2:]:
            before, after = row["before"], row["after"]
            self.assertNotIn(before, ("Baseline", "Baseline-P"))
            self.assertNotIn(after, ("Baseline", "Baseline-P"))
            self.assertEqual(
                set(VARIANTS[after]) - set(VARIANTS[before]), {row["added"]}
            )
            self.assertTrue(set(VARIANTS[before]) < set(VARIANTS[after]))
        parts = {r["term"]: r["acc_pp"] for r in decompose(scores)}
        self.assertAlmostEqual(parts["two_views"], -2)
        self.assertAlmostEqual(parts["sample"], -1)
        self.assertAlmostEqual(parts["feature"], 4)
        self.assertAlmostEqual(parts["propagation"], 0)
        self.assertAlmostEqual(sum(parts.values()), 1)
