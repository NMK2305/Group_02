"""Test the fixed DBLP endpoint and the separation of pilot and remaining seeds."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import validate_dblp as study
from scripts.validate_dblp import EPOCHS, SEEDS, VARIANTS, summarize
from src.data import DATASETS
from src.diagnostics import _digest
from src.stopping import csv_text


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                variant=variant,
                seed=seed,
                epoch=EPOCHS,
                acc=0.8 if variant == "node" and seed == 3 else 0.5,
                nmi=0.4,
                ari=0.3,
                macro_f1=0.5,
                l2_acc=0.55,
            )
            for seed in reversed(SEEDS)
            for variant in VARIANTS
        ]

    def test_paired_comparison_excludes_the_pilot_in_the_second_summary(self):
        records = {(r["group"], r["variant"]): r for r in summarize(self.rows)}
        node = records["all", "node"]
        self.assertEqual(node["seeds"], 10)
        self.assertEqual(node["acc_mean_pct"], 53.0)
        self.assertEqual(node["acc_std_pct"], 9.0)
        self.assertEqual(node["acc_vs_J4_pp"], 3.0)
        self.assertEqual(node["l2_acc_std_pct"], 0.0)
        self.assertEqual(node["wins_vs_scalar"], 1)
        remaining = records["without_pilot", "node"]
        self.assertEqual(remaining["seeds"], 9)
        self.assertEqual(remaining["acc_vs_J4_pp"], 0.0)
        self.assertEqual(remaining["wins_vs_scalar"], 0)

    def test_incomplete_or_duplicate_pairs_and_wrong_epochs_fail(self):
        for rows in (
            self.rows[:-1],
            self.rows + [self.rows[0]],
            [dict(self.rows[0], epoch=100), *self.rows[1:]],
            [dict(self.rows[0], acc=float("nan")), *self.rows[1:]],
        ):
            with self.assertRaises(ValueError):
                list(summarize(rows))

    def test_resume_rejects_an_unrelated_checkpoint(self):
        with TemporaryDirectory() as tmp, patch.object(study, "PROJECT", Path(tmp)):
            root = Path(tmp)
            spec = DATASETS["dblp"]
            checkpoint = root / "checkpoints" / f"dblp-{spec.sha256[:12]}-raw-b256-0.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"original")
            row = dict(
                self.rows[-1],
                dataset="dblp",
                dataset_sha256=spec.sha256,
                checkpoint_sha256=_digest(checkpoint),
                device="cpu",
                kl="mixture",
                normalization="symmetric",
                fusion="scalar",
            )
            path = root / "J4" / "seed-0" / "scores.csv"
            path.parent.mkdir(parents=True)
            path.write_text(csv_text([row]))
            study.trial("J4", 0, root)
            checkpoint.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "identity"):
                study.trial("J4", 0, root)

    def test_mismatched_pretraining_cannot_enter_a_fusion_comparison(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for variant, loss in (("node", 0.2), ("scalar", 0.3)):
                path = root / variant / "seed-2" / f"{variant}.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"losses": {"ae": [0.4], "igae": [loss]}}))
            with self.assertRaisesRegex(ValueError, "Unmatched pretraining"):
                study.paired_rows(2, root)
