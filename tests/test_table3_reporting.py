"""Guard original endpoints, smoke isolation, partial results, and final publication."""

import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.table3_collect import collect
from scripts.table3_report import audit, export, original, summary, REFS
from scripts.table3_gaps import diagnostics
from scripts.table3_track import key


class ReportingTests(unittest.TestCase):
    def test_reference_and_progress(self):
        orig = original()
        self.assertEqual(len(orig), 180)
        with REFS.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 336)
        self.assertEqual(
            len({(r["model"], r["dataset"], r["metric"]) for r in rows}), 336
        )
        progress = summary(orig)
        self.assertEqual(len(progress), 336)
        self.assertEqual(sum(r["status"] == "complete" for r in progress), 72)
        self.assertTrue(all(r["gap_pp"] is None for r in progress if not r["n"]))

    def test_freeze_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "smoke/dblp/0").mkdir(parents=True)
            (base / "smoke/dblp/0/DEC.json").write_text("{}")
            self.assertEqual(len(audit(base)[0]), 180)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                export(base, base / "results", True)
            self.assertFalse((base / "results/frozen").exists())

    def test_reject_partial_or_wrong_archive(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "part.zip"
            with ZipFile(file, "w") as z:
                z.writestr("dblp/0/AE.json", "{}")
            with self.assertRaisesRegex(ValueError, "missing"):
                collect(file, "dblp", Path(d))
            self.assertFalse((Path(d) / "formal").exists())

    def test_keys(self):
        row = original()["amap", "K-Means", 2]
        self.assertEqual(key(row), key(dict(row, wandb_id="updated")))
        self.assertNotEqual(key(row), key(dict(row, seed=1)))

    def test_matched_scale(self):
        rows = diagnostics()["scale_changes"]
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["n"] == 10 for r in rows))
