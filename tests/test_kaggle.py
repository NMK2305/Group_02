"""Check the exact Kaggle input without relying on imports from the source tree."""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.formal import FROZEN, STUDIES
from scripts.package_kaggle import build
from src.data import DATASETS
from src.data.download import PROJECT


class KaggleTest(unittest.TestCase):
    def test_notebook_configuration(self):
        path = PROJECT / "notebooks/kaggle/01_main_experiments_kaggle.ipynb"
        notebook = json.loads(path.read_text())
        cells = {
            c["id"]: "".join(c["source"])
            for c in notebook["cells"]
            if c["cell_type"] == "code"
        }
        for name, code in cells.items():
            compile(code, name, "exec")
        self.assertIn(FROZEN, cells["unpack"])
        self.assertIn('mode = "smoke"', cells["settings"])
        self.assertIn('source_mode = "auto"', cells["settings"])
        self.assertIn('git", "clone', cells["unpack"])
        self.assertIn('choices = ("main", "wiki")', cells["runtime-check"])
        self.assertIn("scripts.tracking_snapshot", cells["sync-wandb"])
        self.assertIn("--wandb-online", cells["sync-wandb"])

    @unittest.skipUnless(os.getenv("DCRN_TEST_DATA") == "1", "requires local datasets")
    def test_offline_bundle(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(build(root / "input.zip")) as bundle:
                manifest = json.loads(bundle.read("dcrn-kaggle.json"))
                self.assertEqual(manifest["source_sha256"], FROZEN)
                for name, digest in manifest["sha256"].items():
                    storage = name + ".bin" if name.startswith("data/raw/") else name
                    data = bundle.read(storage)
                    self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
            for spec in DATASETS.values():
                self.assertEqual(
                    manifest["sha256"]["data/raw/" + spec.filename], spec.sha256
                )
            for study in STUDIES:
                self.assertTrue((root / f"results/formal/{study}.csv").is_file())
            subprocess.run(
                [sys.executable, "-m", "scripts.formal", "--help"],
                cwd=root,
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                check=True,
                stdout=subprocess.DEVNULL,
            )
