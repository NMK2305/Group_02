import csv
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy import sparse

from scripts import formal, tracking_snapshot
from scripts.edge_audit import audit_mask
from src.data import DATASETS, GraphDataset
from src.metrics import METRICS


class FormalTest(unittest.TestCase):
    def test_online_requires_key_and_rejects_smoke(self):
        with patch.dict("os.environ", {"WANDB_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "WANDB_API_KEY"):
                formal.run_seed(None, "dblp", 0, formal.MAIN, "cpu", False, online=True)
            with self.assertRaisesRegex(ValueError, "WANDB_API_KEY"):
                tracking_snapshot.main(["--wandb-online"])
        with patch.dict("os.environ", {"WANDB_API_KEY": "test-only"}):
            with self.assertRaisesRegex(ValueError, "formal run"):
                formal.run_seed(None, "dblp", 0, formal.MAIN, "cpu", True, online=True)

    def test_online_destination_history_and_default_offline(self):
        record = dict(
            dataset="dblp",
            experiment=formal.A,
            variant="Baseline-P-D",
            seed=0,
            correlation_mode="fused",
            propagation_mode="fused",
            gamma=1000,
            gradients=[],
            config={"epochs": 2},
            losses={"total": [2.0, 1.0]},
            scores={"acc": 0.7},
        )
        with patch("wandb.init") as init:
            run = init.return_value.__enter__.return_value
            run.id = "test-id"
            formal.runner.log_run(record)
            self.assertEqual(init.call_args.kwargs["mode"], "offline")
            run.reset_mock()
            self.assertEqual(formal.runner.log_run(record, online=True), "test-id")
            kwargs = init.call_args.kwargs
            self.assertEqual(kwargs["mode"], "online")
            self.assertEqual(kwargs["project"], "dcrn-reproduction")
            self.assertEqual(
                kwargs["entity"], "nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm"
            )
            self.assertEqual(run.log.call_count, 2)
            run.log.assert_called_with({"loss/total": 1.0}, step=2)
            run.summary.update.assert_called_once_with(record["scores"])

    def test_online_sync_upgrades_offline_record_without_retraining(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = formal.folder(root, "dblp", 0)
            directory.mkdir(parents=True)
            ckpt = directory / "joint.pt"
            ckpt.write_bytes(b"checkpoint-bytes")
            digest = formal._digest(ckpt)
            report = formal.endpoint(directory, formal.A)
            record = dict(
                dataset="dblp",
                model=formal.A,
                seed=0,
                device="cpu",
                checkpoint_sha256=digest,
                wandb_id="offline-123",
                wandb_mode="offline",
                scores=dict.fromkeys(METRICS, 0.5),
            )
            formal.save(report, record)
            with (
                patch.dict("os.environ", {"WANDB_API_KEY": "test-only"}),
                patch.object(formal, "checkpoint_for", return_value=ckpt),
                patch.object(formal, "validate"),
                patch.object(formal.runner, "run", side_effect=AssertionError),
                patch.object(
                    formal.runner, "log_run", return_value="online-456"
                ) as log_run,
            ):
                formal.run_seed(
                    root, "dblp", 0, (formal.A,), "cpu", False, True, online=True
                )
                log_run.assert_called_once()
                self.assertTrue(log_run.call_args.kwargs["online"])
                updated = json.loads(report.read_text())
                self.assertEqual(updated["wandb_id"], "online-456")
                self.assertEqual(updated["wandb_mode"], "online")
                self.assertEqual(updated["offline_wandb_id"], "offline-123")
                # Rerunning with online=True skips already-online endpoints.
                formal.run_seed(
                    root, "dblp", 0, (formal.A,), "cpu", False, True, online=True
                )
                self.assertEqual(log_run.call_count, 1)

    def test_tracking_snapshot_online_mode(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"WANDB_API_KEY": "test-only"}),
            patch("wandb.init") as init,
            patch("wandb.Table", side_effect=lambda columns, data: (columns, data)),
        ):
            root = Path(tmp)
            run = init.return_value.__enter__.return_value
            run.id = "snap-online-1"
            receipt = tracking_snapshot.main(
                ["--output", str(root), "--wandb-online"]
            )
            self.assertEqual(receipt["mode"], "online")
            self.assertEqual(receipt["run_id"], "snap-online-1")
            self.assertEqual(
                init.call_args.kwargs["entity"],
                "nguyenminhkhoa2305-i-h-c-qu-c-gia-tp-hcm",
            )
            self.assertTrue((root / "tracking.json").is_file())

    def test_colab_notebooks_scope_git_clone_and_sync(self):
        nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
        for removed in (
            "02_paper_ablation.ipynb",
            "03_dual_reduction.ipynb",
            "08_custom_ablation.ipynb",
        ):
            self.assertFalse((nb_dir / removed).exists())
        for kept in ("01_main_experiments.ipynb", "09_new_dataset.ipynb"):
            path = nb_dir / kept
            self.assertTrue(path.is_file())
            notebook = json.loads(path.read_text())
            code_cells = [
                "".join(c["source"])
                for c in notebook["cells"]
                if c["cell_type"] == "code"
            ]
            for idx, code in enumerate(code_cells):
                compile(code, f"{kept}#cell-{idx}", "exec")
            joined = "\n".join(code_cells)
            self.assertIn("git\", \"clone", joined)
            self.assertIn("--wandb-online", joined)
            self.assertIn("scripts.tracking_snapshot", joined)

    def test_paper_values_and_study_scope(self):
        refs = formal.references()
        self.assertEqual(len(refs), 168)
        self.assertEqual(refs["3", "dblp", formal.A, "acc"], (79.66, 0.25))
        self.assertEqual(refs["3", "acm", formal.A, "nmi"], (71.56, 0.61))
        self.assertEqual(refs["4", "acm", formal.A, "nmi"], (71.56, 0.52))
        self.assertEqual(formal.settings("pubmed", formal.A, False)[0].alpha, 0.1)
        self.assertEqual(formal.settings("wiki", formal.A, False)[0].lr, 1e-4)
        self.assertEqual(formal.runner.source_digest(), formal.FROZEN)

    def test_all_models_resume_and_reject_damage(self):
        spec = replace(DATASETS["acm"], nodes=12, features=5, edges=11)
        graph = GraphDataset(
            spec,
            sparse.csr_matrix(np.eye(12, 5, dtype=np.float32)),
            sparse.diags(
                [1, 1], [-1, 1], shape=(12, 12), format="csr", dtype=np.float32
            ),
            np.arange(12) % 3,
        )
        with (
            TemporaryDirectory() as tmp,
            patch.dict(DATASETS, acm=spec),
            patch.object(formal, "load_dataset", return_value=graph),
            patch.object(formal.runner, "load_dataset", return_value=graph),
            redirect_stdout(StringIO()),
        ):
            root = Path(tmp)
            args = root, "acm", 0, formal.MODELS, "cpu", True, False
            formal.run_seed(*args)
            rows = formal.read_runs(root, True)
            self.assertEqual(len(rows), 7)
            self.assertEqual(len({r["checkpoint_sha256"] for r in rows.values()}), 1)
            with patch.object(formal.runner, "run", side_effect=AssertionError):
                formal.run_seed(*args)
            folder = formal.folder(root, "acm", 0)
            r = json.loads((folder / "DCRN-A.json").read_text())
            with self.assertRaises(ValueError):
                formal.validate(r, "acm", 0, formal.A)
            for field, value in (
                ("source_sha256", "wrong"),
                ("edge_mode", "random"),
                ("config", {}),
            ):
                with self.assertRaises(ValueError):
                    formal.validate({**r, field: value}, "acm", 0, formal.A, True)
            r["losses"]["total"][0] += 1
            with self.assertRaises(ValueError):
                formal.validate(r, "acm", 0, formal.A, True)
            (folder / "joint.pt").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                formal.run_seed(*args)

    def test_partial_attribute_export_and_bad_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "runs/attributes/wiki/0.json"
            row = dict(
                dataset="wiki",
                dataset_sha256=DATASETS["wiki"].sha256,
                seed=0,
                model="K-Means",
                source=formal.FROZEN,
                n_init=20,
                **dict.fromkeys(METRICS, 0.25),
            )
            formal.save(path, row)
            formal.summarize(root)
            with (root / "wiki.csv").open() as f:
                trial = next(r for r in csv.DictReader(f) if r["model"] == "K-Means")
            self.assertEqual(
                (trial["n"], trial["mean_pct"], trial["status"]),
                ("1", "25.0", "partial"),
            )
            formal.save(path, dict(row, n_init=1))
            with self.assertRaises(ValueError):
                formal.summarize(root)

    def test_mask_audit_does_not_use_labels_to_select_links(self):
        graph = GraphDataset(
            DATASETS["acm"],
            sparse.eye(12),
            sparse.diags(
                [1, 1], [-1, 1], shape=(12, 12), format="csr", dtype=np.float32
            ),
            np.arange(12),
        )
        for mode in ("similarity", "random"):
            a = audit_mask(graph, np.eye(12), 0, mode)
            b = audit_mask(replace(graph, labels=np.zeros(12)), np.eye(12), 0, mode)
            self.assertEqual((a["removed"], a["initial_isolates"]), (1, 0))
            self.assertEqual(a["new_isolates"], b["new_isolates"])
            self.assertEqual((a["same_class_pct"], b["same_class_pct"]), (0, 100))

    def test_partial_full_and_paired_comparisons(self):
        runs = {}
        with (
            TemporaryDirectory() as tmp,
            patch.object(formal, "read_runs", return_value=runs),
        ):
            root = Path(tmp)
            for seed in range(10):
                for model, value in (
                    (formal.A, 0.7),
                    ("DFCN", 0.6),
                    (formal.RANDOM, 0.72),
                ):
                    runs["dblp", model, seed] = dict(
                        dataset="dblp",
                        model=model,
                        seed=seed,
                        **dict.fromkeys(METRICS, value),
                    )
                if seed in (0, 9):
                    formal.summarize(root)
                    with (root / "main.csv").open() as f:
                        row = next(csv.DictReader(f))
                    if seed == 0:
                        self.assertEqual(row["status"], "partial")
                        self.assertEqual(row["gap_pp"], "")
                        self.assertEqual(row["std_pct"], "")
            self.assertEqual(row["status"], "complete")
            self.assertAlmostEqual(float(row["gap_pp"]), -9.66)
            self.assertAlmostEqual(float(row["relative_error_pct"]), 966 / 79.66)
            with (root / "pairs.csv").open() as f:
                pair = next(r for r in csv.DictReader(f) if r["study"] == "custom")
            self.assertAlmostEqual(float(pair["mean_change_pp"]), 2)
            self.assertEqual(pair["wins"], "10")
            with (root / "wiki.csv").open() as f:
                self.assertTrue(all(not r["paper_pct"] for r in csv.DictReader(f)))
