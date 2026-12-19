"""Log verified baseline scores to a user-selected W&B project, retaining stable run IDs."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

from scripts.table3_report import audit
from scripts.table3_run import OUTPUT
from src.metrics import METRICS
from src.data import DATASETS
from src.data.download import atomic_output

ENTITY = os.environ.get("WANDB_ENTITY")
PROJECT = os.environ.get("WANDB_PROJECT", "dcrn-reproduction")
GROUP = "table3-full-v1"


def key(row):
    """Content-specific ID per experiment, avoiding collisions with the earlier Colab runs."""
    encoded = json.dumps(
        {k: v for k, v in row.items() if k != "wandb_id"}, sort_keys=True
    ).encode()
    return "t3" + hashlib.sha256(encoded).hexdigest()[:20]


def track(root, datasets=None, upload=False):
    """Verify existing project entries and upload only missing, locally audited endpoints."""
    import wandb

    if not ENTITY:
        raise ValueError("Set WANDB_ENTITY to the intended tracking workspace.")
    data, _ = audit(root)
    pending = {
        key(r): r
        for r in data.values()
        if r["model"] not in ("DFCN", "DCRN-A")
        and (not datasets or r["dataset"] in datasets)
    }

    def verify(wait_for_all=False):
        # Recently indexed runs may briefly lack summaryMetrics on a replica.
        valid, seen = set(), set()
        filters = {"group": GROUP}
        if datasets and len(datasets) == 1:
            filters["config.dataset"] = datasets[0]
        for attempt in range(6):
            if attempt:
                time.sleep(6 * attempt)
            runs = wandb.Api(timeout=120).runs(
                f"{ENTITY}/{PROJECT}",
                filters=filters,
                per_page=50,
                lazy=False,
                order="-created_at" if attempt % 2 else "+created_at",
            )
            for r in runs:
                if r.id not in pending or r.id in valid:
                    continue
                seen.add(r.id)
                row = pending[r.id]
                if r.state != "finished" or any(
                    k not in r.summary_metrics for k in METRICS
                ):
                    continue
                if any(
                    not math.isclose(r.summary_metrics[k], row[k], abs_tol=1e-7)
                    for k in METRICS
                ):
                    raise ValueError(f"Score mismatch {r.id}")
                if any(
                    r.config.get(k) != row[k]
                    for k in ("dataset", "model", "seed", "source")
                ):
                    raise ValueError(f"Inconsistent W&B metadata {r.id}")
                valid.add(r.id)
            if valid == set(pending) or (not wait_for_all and seen == valid):
                break
        if seen - valid:
            raise RuntimeError(f"Pending W&B summaries for {len(seen - valid)} runs")
        return valid

    valid = verify()
    print(len(valid), "verified,", len(pending) - len(valid), "missing", flush=True)
    if upload:
        for id_, r in pending.items():
            if id_ in valid:
                continue
            ds, m, s = r["dataset"], r["model"], r["seed"]
            if m == "K-Means":
                cfg = dict(
                    seed=s,
                    source=r["source"],
                    dataset=ds,
                    dataset_sha256=DATASETS[ds].sha256,
                    device="cpu",
                    n_init=20,
                    preprocessing="raw",
                )
                losses = []
            else:
                record = json.loads(
                    (root / "formal" / ds / str(s) / f"{m}.json").read_text()
                )
                cfg = record["meta"]
                losses = record["history"]
            with wandb.init(
                project=PROJECT,
                entity=ENTITY,
                group=GROUP,
                job_type=m,
                id=id_,
                resume="never",
                name=f"table3-{ds}-{m}-{s}",
                mode="online",
                save_code=False,
                config=dict(**cfg, model=m, experiment=m),
                settings=wandb.Settings(silent=True),
            ) as run:
                for i, value in enumerate(losses, 1):
                    run.log({"loss/total": value}, step=i)
                scores = {k: r[k] for k in METRICS}
                if not losses:
                    run.log(scores, step=1)
                run.summary.update(scores)
            print(ds, m, s, id_, flush=True)
        valid = verify(True)
    for id_ in valid:
        r = pending[id_]
        ds, m, s = r["dataset"], r["model"], r["seed"]
        with atomic_output(root / "formal" / ds / str(s) / f"{m}.wandb-id") as tmp:
            tmp.write_text(id_ + "\n")
    print(len(valid), "verified of", len(pending))
    if upload and valid != set(pending):
        raise RuntimeError("Some uploads are pending verification.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    track(args.root, args.datasets, args.upload)
